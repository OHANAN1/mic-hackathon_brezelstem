"""
soap_flow — predict SOAP descriptors from image features.

Contents
--------
* Data handling for a dict {"soap_descriptor": ..., "image_features": ...}
* Preprocessing: standardisation + (optional) whitened PCA of the SOAP target
* Models
    - MeanBaseline, RidgeBaseline, KNNBaseline   (sklearn)
    - MLPRegressor                                (torch, MSE)
    - ConditionalFlowMatching                     (torch, rectified-flow / CFM)
        source="noise" : x0 ~ N(0, I)                  (standard conditional generator)
        source="ridge" : x0 = ridge(c) + sigma * eps   (flow refines a cheap prediction)
* Metrics
    - point       : RMSE, MAE, R2, cosine similarity, SOAP kernel distance
    - retrieval   : top-k accuracy, MRR, median rank (does the prediction identify
                    the correct structure among all test structures?)
    - distribution: MMD (RBF), Frechet distance
    - probabilistic (sample-based models): energy score, spread/skill, coverage
* High-level helpers: `split_data`, `fit_all`, `evaluate_all`, `print_report`

Typical use
-----------
    import soap_flow as sf
    predictor, results = sf.main(data, n_folds=5)      # CV + test, returns the model
    soap = predictor.predict(new_image_features)

Model comparison (all baselines):
    import soap_flow as sf
    data = {"soap_descriptor": Y, "image_features": X}
    splits = sf.split_data(data, seed=0)
    models, prep = sf.fit_all(splits)
    results = sf.evaluate_all(models, prep, splits)
    sf.print_report(results)
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

SOAP_KEY = "soap_descriptor"
IMG_KEY = "image_features"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def _to_numpy(a):
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def to_matrix(v) -> np.ndarray:
    """Turn an array / tensor / list of per-sample arrays into (N, D) float32.

    Per-atom SOAP given as a list of (n_atoms_i, D) arrays with varying n_atoms
    is averaged over atoms (= the usual 'average SOAP' structure descriptor).
    """
    if isinstance(v, (list, tuple)):
        items = [_to_numpy(a).astype(np.float32) for a in v]
        shapes = {a.shape for a in items}
        if len(shapes) > 1:  # variable atom count -> average over atoms
            items = [a.reshape(-1, a.shape[-1]).mean(0) for a in items]
        v = np.stack(items)
    v = _to_numpy(v).astype(np.float32)
    return v.reshape(len(v), -1)


def get_xy(data: dict) -> tuple[np.ndarray, np.ndarray]:
    X = to_matrix(data[IMG_KEY])
    Y = to_matrix(data[SOAP_KEY])
    if len(X) != len(Y):
        raise ValueError(f"{len(X)} image feature rows vs {len(Y)} SOAP rows")
    return X, Y


@dataclass
class Splits:
    X_train: np.ndarray
    Y_train: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    X_test: np.ndarray
    Y_test: np.ndarray


def split_data(data: dict, val_frac=0.1, test_frac=0.1, groups=None, seed=0) -> Splits:
    """Random train/val/test split.

    If several images belong to the same structure, pass `groups` (one id per
    sample) so that a structure never appears in both train and test —
    otherwise the test scores are leaked and far too optimistic.
    """
    X, Y = get_xy(data)
    idx = np.arange(len(X))
    if groups is None:
        tr, te = train_test_split(idx, test_size=test_frac, random_state=seed)
        tr, va = train_test_split(tr, test_size=val_frac / (1 - test_frac), random_state=seed)
    else:
        groups = np.asarray(groups)
        gss = GroupShuffleSplit(1, test_size=test_frac, random_state=seed)
        tr, te = next(gss.split(idx, groups=groups))
        gss = GroupShuffleSplit(1, test_size=val_frac / (1 - test_frac), random_state=seed)
        tr_i, va_i = next(gss.split(tr, groups=groups[tr]))
        tr, va = tr[tr_i], tr[va_i]
    return Splits(X[tr], Y[tr], X[va], Y[va], X[te], Y[te])


class Preprocessor:
    """Standardise X; standardise Y and project it to a whitened PCA latent z.

    SOAP vectors are high-dimensional and strongly correlated, so modelling a
    whitened PCA latent is much easier for the flow. `n_components` may be an
    int, a variance fraction (e.g. 0.999) or None (no PCA).
    """

    def __init__(self, n_components=0.999):
        self.n_components = n_components

    def fit(self, X, Y):
        self.xs = StandardScaler().fit(X)
        self.ys = StandardScaler().fit(Y)
        self.pca = None
        if self.n_components is not None:
            self.pca = PCA(self.n_components, whiten=True, svd_solver="full")
            self.pca.fit(self.ys.transform(Y))
        return self

    @property
    def z_dim(self):
        return self.pca.n_components_ if self.pca is not None else self.ys.n_features_in_

    def x(self, X):
        return self.xs.transform(X).astype(np.float32)

    def y_to_z(self, Y):
        Z = self.ys.transform(Y)
        return (self.pca.transform(Z) if self.pca is not None else Z).astype(np.float32)

    def z_to_y(self, Z):
        if self.pca is not None:
            Z = self.pca.inverse_transform(Z)
        return self.ys.inverse_transform(Z).astype(np.float32)


# ----------------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------------
class SinusoidalTime(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim

    def forward(self, t):  # t: (B,)
        half = self.dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
        ang = t[:, None] * freqs[None] * 2 * math.pi
        return torch.cat([ang.sin(), ang.cos()], -1)


class ResBlock(nn.Module):
    """Pre-norm residual MLP block with FiLM conditioning."""

    def __init__(self, h, cond_dim, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(h, elementwise_affine=False)
        self.film = nn.Linear(cond_dim, 2 * h)
        self.net = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Dropout(dropout), nn.Linear(h, h))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, cond):
        scale, shift = self.film(cond).chunk(2, -1)
        return x + self.net(self.norm(x) * (1 + scale) + shift)


class VelocityNet(nn.Module):
    """v_theta(z_t, t, c): velocity field of the conditional flow."""

    def __init__(self, z_dim, c_dim, hidden=512, depth=4, t_dim=64, dropout=0.0):
        super().__init__()
        self.t_emb = nn.Sequential(SinusoidalTime(t_dim), nn.Linear(t_dim, hidden), nn.SiLU())
        self.c_emb = nn.Sequential(nn.Linear(c_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.inp = nn.Linear(z_dim + hidden, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden, hidden, dropout) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, z_dim))

    def forward(self, z, t, c):
        ce = self.c_emb(c)
        cond = self.t_emb(t) + ce
        h = self.inp(torch.cat([z, ce], -1))
        for b in self.blocks:
            h = b(h, cond)
        return self.out(h)


class RegressorNet(nn.Module):
    """Deterministic c -> z regressor with the same body as VelocityNet."""

    def __init__(self, z_dim, c_dim, hidden=512, depth=4, dropout=0.0):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(c_dim, hidden), nn.SiLU())
        self.cond = nn.Linear(c_dim, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden, hidden, dropout) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, z_dim))

    def forward(self, c):
        h, cond = self.inp(c), self.cond(c)
        for b in self.blocks:
            h = b(h, cond)
        return self.out(h)


# ----------------------------------------------------------------------------
# Training utility
# ----------------------------------------------------------------------------
@dataclass
class TrainConfig:
    epochs: int = 300
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 40          # early stopping on validation loss
    hidden: int = 512
    depth: int = 4
    dropout: float = 0.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    verbose: bool = True


def _train(net, loss_fn, train_tensors, val_tensors, cfg: TrainConfig, name=""):
    torch.manual_seed(cfg.seed)
    dev = cfg.device
    net.to(dev)
    tr = [t.to(dev) for t in train_tensors]
    va = [t.to(dev) for t in val_tensors]
    n = len(tr[0])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    best, best_state, bad = float("inf"), None, 0
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    for ep in range(cfg.epochs):
        net.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        for i in range(0, n, cfg.batch_size):
            b = perm[i : i + cfg.batch_size]
            loss = loss_fn(net, *[t[b] for t in tr])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            # fixed seed -> the stochastic flow-matching val loss is comparable across epochs
            torch.manual_seed(1234)
            vl = float(loss_fn(net, *va))
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
        if cfg.verbose and (ep % 20 == 0 or bad == 0 and ep % 5 == 0):
            print(f"[{name}] epoch {ep:4d}  val loss {vl:.4f}  best {best:.4f}")
        if bad >= cfg.patience:
            break
    net.load_state_dict(best_state)
    net.eval()
    return net


# ----------------------------------------------------------------------------
# Models (all operate in the preprocessed spaces: x -> z)
# ----------------------------------------------------------------------------
class MeanBaseline:
    stochastic = False

    def fit(self, X, Z, Xv=None, Zv=None):
        self.mu = Z.mean(0)
        return self

    def predict(self, X):
        return np.repeat(self.mu[None], len(X), 0)


class RidgeBaseline:
    stochastic = False

    def fit(self, X, Z, Xv=None, Zv=None):
        self.m = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(X, Z)
        return self

    def predict(self, X):
        return self.m.predict(X).astype(np.float32)


class KNNBaseline:
    stochastic = False

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, Z, Xv=None, Zv=None):
        self.m = KNeighborsRegressor(self.k, weights="distance").fit(X, Z)
        return self

    def predict(self, X):
        return self.m.predict(X).astype(np.float32)


class MLPRegressor:
    stochastic = False

    def __init__(self, cfg: TrainConfig | None = None):
        self.cfg = cfg or TrainConfig()

    def fit(self, X, Z, Xv, Zv):
        c = self.cfg
        self.net = RegressorNet(Z.shape[1], X.shape[1], c.hidden, c.depth, c.dropout)
        loss = lambda net, x, z: ((net(x) - z) ** 2).mean()
        T = lambda a: torch.as_tensor(a)
        self.net = _train(self.net, loss, (T(X), T(Z)), (T(Xv), T(Zv)), c, "mlp")
        return self

    @torch.no_grad()
    def predict(self, X):
        return self.net(torch.as_tensor(X).to(self.cfg.device)).cpu().numpy()


class ConditionalFlowMatching:
    """Conditional flow matching with straight (rectified-flow) paths.

    Training:  z_t = (1 - t) x0 + t z1,  target velocity u = z1 - x0,
               loss = || v_theta(z_t, t, c) - u ||^2,  t ~ U(0, 1)
    Sampling:  integrate dz/dt = v_theta(z, t, c) from t=0 to 1 (Heun).

    source="noise": x0 ~ N(0, I)                     -> a full conditional generative model
    source="ridge": x0 = ridge(c) + sigma * N(0, I)  -> 'distribution transport' from a
                    cheap linear prediction to the data; usually easier and shorter paths.
    """

    stochastic = True

    def __init__(self, cfg: TrainConfig | None = None, source="noise", sigma=None,
                 steps=50, t_sampling="logit_normal"):
        self.cfg = cfg or TrainConfig()
        self.source = source
        self.sigma = sigma if sigma is not None else (1.0 if source == "noise" else 0.5)
        self.steps = steps
        self.t_sampling = t_sampling

    def _base(self, X):
        if self.source == "noise":
            return np.zeros((len(X), self.z_dim), np.float32)
        return self.ridge.predict(X)

    def _t(self, n, dev):
        if self.t_sampling == "logit_normal":  # more weight to the middle of the path
            return torch.sigmoid(torch.randn(n, device=dev))
        return torch.rand(n, device=dev)

    def fit(self, X, Z, Xv, Zv):
        c = self.cfg
        self.z_dim = Z.shape[1]
        if self.source == "ridge":
            self.ridge = RidgeBaseline().fit(X, Z)
        self.net = VelocityNet(Z.shape[1], X.shape[1], c.hidden, c.depth, dropout=c.dropout)
        sigma = self.sigma

        def loss(net, x, z1, base):
            x0 = base + sigma * torch.randn_like(z1)
            t = self._t(len(z1), z1.device)
            zt = (1 - t[:, None]) * x0 + t[:, None] * z1
            return ((net(zt, t, x) - (z1 - x0)) ** 2).mean()

        T = lambda a: torch.as_tensor(a)
        self.net = _train(self.net, loss,
                          (T(X), T(Z), T(self._base(X))),
                          (T(Xv), T(Zv), T(self._base(Xv))), c, f"cfm-{self.source}")
        return self

    @torch.no_grad()
    def sample(self, X, n_samples=32, steps=None, batch=4096, seed=0):
        """Returns (n_samples, N, z_dim)."""
        steps = steps or self.steps
        dev = self.cfg.device
        g = torch.Generator(device="cpu").manual_seed(seed)
        Xt = torch.as_tensor(X)
        base = torch.as_tensor(self._base(X))
        out = np.empty((n_samples, len(X), self.z_dim), np.float32)
        ts = torch.linspace(0, 1, steps + 1)
        for s in range(n_samples):
            for i in range(0, len(X), batch):
                c = Xt[i : i + batch].to(dev)
                z = (base[i : i + batch] + self.sigma *
                     torch.randn(len(c), self.z_dim, generator=g)).to(dev)
                for k in range(steps):  # Heun (2nd order) integrator
                    t0, t1 = ts[k].item(), ts[k + 1].item()
                    tt0 = torch.full((len(c),), t0, device=dev)
                    tt1 = torch.full((len(c),), t1, device=dev)
                    v0 = self.net(z, tt0, c)
                    zp = z + (t1 - t0) * v0
                    v1 = self.net(zp, tt1, c)
                    z = z + (t1 - t0) * 0.5 * (v0 + v1)
                out[s, i : i + batch] = z.cpu().numpy()
        return out

    def predict(self, X, n_samples=32):
        """Point prediction = mean over samples (approximates E[z | c])."""
        return self.sample(X, n_samples).mean(0)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _l2n(A, eps=1e-12):
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + eps)


def point_metrics(Y_true, Y_pred) -> dict:
    """Metrics in the original SOAP space.

    cos     : cosine similarity = linear SOAP kernel k(p, p') of normalised vectors
    soap_d  : SOAP kernel distance sqrt(2 - 2k), the standard SOAP metric
    """
    err = Y_pred - Y_true
    ss_res = (err ** 2).sum()
    ss_tot = ((Y_true - Y_true.mean(0)) ** 2).sum()
    cos = (_l2n(Y_true) * _l2n(Y_pred)).sum(1)
    return {
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mae": float(np.abs(err).mean()),
        "r2": float(1 - ss_res / ss_tot),
        "rel_l2": float(np.mean(np.linalg.norm(err, axis=1) / (np.linalg.norm(Y_true, axis=1) + 1e-12))),
        "cos_mean": float(cos.mean()),
        "soap_dist": float(np.sqrt(np.clip(2 - 2 * cos, 0, None)).mean()),
    }


def retrieval_metrics(Y_true, Y_pred, ks=(1, 5, 10), center=True) -> dict:
    """Rank the true SOAP of each test sample among all test SOAPs.

    Answers: 'is the prediction closer to its own structure than to any other?'
    Centering removes the large shared component SOAP vectors have, which
    otherwise makes all cosine similarities ~1. Memory is O(N^2).
    """
    T, P = Y_true, Y_pred
    if center:
        mu = Y_true.mean(0)
        T, P = T - mu, P - mu
    S = _l2n(P) @ _l2n(T).T
    rank = (S > np.diag(S)[:, None]).sum(1)  # 0 = correct structure ranked first
    out = {f"top{k}": float((rank < k).mean()) for k in ks}
    out["mrr"] = float((1.0 / (rank + 1)).mean())
    out["median_rank"] = float(np.median(rank + 1))
    return out


def mmd_rbf(A, B, max_n=2000, seed=0) -> float:
    """Unbiased MMD^2 with RBF kernel, bandwidth from the median heuristic."""
    rng = np.random.default_rng(seed)
    A = A[rng.permutation(len(A))[:max_n]].astype(np.float64)
    B = B[rng.permutation(len(B))[:max_n]].astype(np.float64)
    XY = np.concatenate([A, B])
    sq = (XY ** 2).sum(1)
    D = np.maximum(sq[:, None] + sq[None] - 2 * XY @ XY.T, 0)
    bw = np.median(D[np.triu_indices(len(XY), 1)])
    K = np.exp(-D / (bw + 1e-12))
    n, m = len(A), len(B)
    Kaa, Kbb, Kab = K[:n, :n], K[n:, n:], K[:n, n:]
    return float((Kaa.sum() - np.trace(Kaa)) / (n * (n - 1))
                 + (Kbb.sum() - np.trace(Kbb)) / (m * (m - 1)) - 2 * Kab.mean())


def frechet_distance(A, B) -> float:
    import warnings
    from scipy.linalg import sqrtm
    mu1, mu2 = A.mean(0), B.mean(0)
    s1, s2 = np.cov(A, rowvar=False), np.cov(B, rowvar=False)
    with warnings.catch_warnings():  # singular for collapsed predictors (e.g. mean)
        warnings.simplefilter("ignore")
        cs = sqrtm(s1 @ s2)
    if np.iscomplexobj(cs):
        cs = cs.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs))


def distribution_metrics(Z_true, Z_gen) -> dict:
    """Does the set of predictions look like the set of real SOAPs?

    Regression models collapse towards the conditional mean and lose variance,
    which shows up here even when RMSE looks good. Computed in the whitened
    latent, where every direction is on the same scale.
    """
    return {
        "mmd2": mmd_rbf(Z_true, Z_gen),
        "frechet": frechet_distance(Z_true, Z_gen),
        "var_ratio": float(Z_gen.var(0).sum() / Z_true.var(0).sum()),  # 1 = right spread
    }


def energy_score(samples, Z_true) -> float:
    """Multivariate CRPS (lower is better). samples: (S, N, d).

    ES = E||X - y|| - 0.5 E||X - X'||. For a deterministic prediction (S=1)
    it reduces to the mean Euclidean error, so all models are comparable.
    """
    S = samples.shape[0]
    t1 = np.linalg.norm(samples - Z_true[None], axis=2).mean(0)
    if S == 1:
        return float(t1.mean())
    t2 = np.zeros(len(Z_true))
    for i in range(S):
        for j in range(i + 1, S):
            t2 += np.linalg.norm(samples[i] - samples[j], axis=1)
    t2 = t2 / (S * (S - 1) / 2)
    return float((t1 - 0.5 * t2).mean())


def probabilistic_metrics(samples, Z_true, level=0.9) -> dict:
    """Calibration of a sample-based predictor (in the whitened latent).

    spread_skill: ensemble spread / error of the ensemble mean, ~1 if calibrated,
                  <1 over-confident, >1 under-confident.
    coverage    : fraction of true values inside the central `level` interval
                  of the samples, averaged over dimensions (target = level).
    """
    S = samples.shape[0]
    mean = samples.mean(0)
    rmse = np.sqrt(((mean - Z_true) ** 2).mean())
    spread = np.sqrt(samples.var(0, ddof=1).mean() * (S + 1) / S)
    lo, hi = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2], axis=0)
    cov = ((Z_true >= lo) & (Z_true <= hi)).mean()
    single = np.sqrt(((samples[0] - Z_true) ** 2).mean())
    return {
        "energy_score": energy_score(samples, Z_true),
        "spread_skill": float(spread / rmse),
        f"coverage{int(level * 100)}": float(cov),
        "rmse_single_sample": float(single),
        "rmse_sample_mean": float(rmse),
    }


# ----------------------------------------------------------------------------
# High-level helpers
# ----------------------------------------------------------------------------
def default_models(cfg: TrainConfig | None = None) -> dict:
    cfg = cfg or TrainConfig()
    return {
        "mean": MeanBaseline(),
        "ridge": RidgeBaseline(),
        "knn": KNNBaseline(5),
        "mlp": MLPRegressor(cfg),
        "cfm_noise": ConditionalFlowMatching(cfg, source="noise"),
        "cfm_ridge": ConditionalFlowMatching(cfg, source="ridge"),
    }


def fit_all(splits: Splits, models: dict | None = None, n_components=0.999,
            cfg: TrainConfig | None = None):
    prep = Preprocessor(n_components).fit(splits.X_train, splits.Y_train)
    Xtr, Ztr = prep.x(splits.X_train), prep.y_to_z(splits.Y_train)
    Xva, Zva = prep.x(splits.X_val), prep.y_to_z(splits.Y_val)
    if cfg and cfg.verbose or cfg is None:
        print(f"SOAP dim {splits.Y_train.shape[1]} -> latent dim {prep.z_dim}; "
              f"image feature dim {splits.X_train.shape[1]}; n_train {len(Xtr)}")
    models = models or default_models(cfg)
    for name, m in models.items():
        m.fit(Xtr, Ztr, Xva, Zva)
    return models, prep


def evaluate_model(model, prep: Preprocessor, X, Y, n_samples=32) -> dict:
    Xp, Zt = prep.x(X), prep.y_to_z(Y)
    res = {}
    if getattr(model, "stochastic", False):
        samples = model.sample(Xp, n_samples)
        Zp = samples.mean(0)
        res.update(probabilistic_metrics(samples, Zt))
        res.update(distribution_metrics(Zt, samples[0]))  # one draw per input
    else:
        Zp = model.predict(Xp)
        res["energy_score"] = energy_score(Zp[None], Zt)
        res.update(distribution_metrics(Zt, Zp))
    Yp = prep.z_to_y(Zp)
    res.update(point_metrics(Y, Yp))
    res.update(retrieval_metrics(Y, Yp))
    return res


def evaluate_all(models: dict, prep: Preprocessor, splits: Splits, n_samples=32) -> dict:
    X, Y = splits.X_test, splits.Y_test
    results = {}
    # ceiling set by the PCA truncation: the best any latent-space model can do
    results["pca_oracle"] = {**point_metrics(Y, prep.z_to_y(prep.y_to_z(Y))),
                             **retrieval_metrics(Y, prep.z_to_y(prep.y_to_z(Y)))}
    for name, m in models.items():
        results[name] = evaluate_model(m, prep, X, Y, n_samples)
    return results


REPORT_COLS = ["rmse", "r2", "cos_mean", "soap_dist", "top1", "top5", "mrr",
               "energy_score", "mmd2", "frechet", "var_ratio", "spread_skill", "coverage90"]


def print_report(results: dict, cols=REPORT_COLS):
    w = max(len(k) for k in results) + 2
    print("model".ljust(w) + "".join(c[:11].rjust(12) for c in cols))
    for name, r in results.items():
        row = "".join((f"{r[c]:12.4f}" if c in r else " " * 11 + "-") for c in cols)
        print(name.ljust(w) + row)


# ----------------------------------------------------------------------------
# End-to-end: cross-validate, train final model, test, return it
# ----------------------------------------------------------------------------
MAIN_METRICS = ["rmse", "r2", "cos_mean", "soap_dist", "top1", "top5", "mrr",
                "energy_score", "mmd2", "var_ratio", "spread_skill", "coverage90"]


class SoapPredictor:
    """Trained model + preprocessing; works directly on raw image features / SOAP."""

    def __init__(self, model, prep: Preprocessor):
        self.model, self.prep = model, prep

    def predict(self, image_features, n_samples=32) -> np.ndarray:
        """(N, img_dim) -> (N, soap_dim): mean of `n_samples` flow samples."""
        X = self.prep.x(to_matrix(image_features))
        if getattr(self.model, "stochastic", False):
            return self.prep.z_to_y(self.model.predict(X, n_samples))
        return self.prep.z_to_y(self.model.predict(X))

    def sample(self, image_features, n_samples=32, seed=0) -> np.ndarray:
        """(N, img_dim) -> (n_samples, N, soap_dim): plausible SOAPs per image."""
        X = self.prep.x(to_matrix(image_features))
        Z = self.model.sample(X, n_samples, seed=seed)
        return np.stack([self.prep.z_to_y(z) for z in Z])

    def evaluate(self, image_features, soap, n_samples=32) -> dict:
        return evaluate_model(self.model, self.prep, to_matrix(image_features),
                              to_matrix(soap), n_samples)


def _holdout(idx, frac, groups, seed):
    """Split indices `idx` into (keep, held_out), group-aware if groups given."""
    if groups is None:
        return train_test_split(idx, test_size=frac, random_state=seed)
    a, b = next(GroupShuffleSplit(1, test_size=frac, random_state=seed)
                .split(idx, groups=groups[idx]))
    return idx[a], idx[b]


def _fit_one(X, Y, tr, va, make_model, n_components):
    prep = Preprocessor(n_components).fit(X[tr], Y[tr])
    model = make_model()
    model.fit(prep.x(X[tr]), prep.y_to_z(Y[tr]), prep.x(X[va]), prep.y_to_z(Y[va]))
    return SoapPredictor(model, prep)


def _summarise(fold_results, metrics):
    out = {}
    for m in metrics:
        vals = [r[m] for r in fold_results if m in r]
        if vals:
            out[m] = (float(np.mean(vals)), float(np.std(vals)))
    return out


def main(data: dict, source="noise", n_folds=5, test_frac=0.1, val_frac=0.1,
         groups=None, n_components=0.999, cfg: TrainConfig | None = None,
         n_samples=32, metrics=MAIN_METRICS, compare_baseline=True, seed=0):
    """Train, cross-validate and test the conditional flow-matching model.

    1. Hold out a test set (`test_frac`) that is used exactly once, at the end.
    2. K-fold cross-validation on the remaining development set: for each fold,
       train on K-1 folds (minus a small inner split for early stopping) and
       evaluate on the left-out fold -> mean ± std of each metric.
    3. Retrain on the full development set and evaluate on the test set.
    4. Return the trained model.

    Parameters
    ----------
    data       : dict with "soap_descriptor" and "image_features"
    source     : "noise" or "ridge" (start distribution of the flow)
    n_folds    : number of CV folds; 0 or 1 skips cross-validation
    groups     : optional structure id per sample. Use it if several images
                 show the same structure, so no structure leaks across splits.
    compare_baseline : also score an MLP regressor the same way, as a reference

    Note: retrieval metrics (top-k, MRR) rank against all samples in the
    evaluated set, so they get harder as that set grows; compare them only
    between models evaluated on the same set.

    Returns
    -------
    predictor : SoapPredictor  (call .predict / .sample on raw image features)
    results   : dict with "cv" (mean, std per metric) and "test" metrics
    """
    cfg = cfg or TrainConfig()
    X, Y = get_xy(data)
    groups = None if groups is None else np.asarray(groups)
    idx = np.arange(len(X))
    dev, test = _holdout(idx, test_frac, groups, seed)

    candidates = {"cfm": lambda: ConditionalFlowMatching(cfg, source=source)}
    if compare_baseline:
        candidates["mlp_baseline"] = lambda: MLPRegressor(cfg)

    results = {"cv": {}, "test": {}}

    # --- 2. cross-validation on the development set -------------------------
    if n_folds and n_folds > 1:
        from sklearn.model_selection import GroupKFold, KFold
        if groups is None:
            folds = KFold(n_folds, shuffle=True, random_state=seed).split(dev)
        else:
            folds = GroupKFold(n_folds).split(dev, groups=groups[dev])
        fold_res = {name: [] for name in candidates}
        for k, (a, b) in enumerate(folds):
            tr_all, held = dev[a], dev[b]
            tr, va = _holdout(tr_all, val_frac, groups, seed + k)
            for name, make in candidates.items():
                pred = _fit_one(X, Y, tr, va, make, n_components)
                r = pred.evaluate(X[held], Y[held], n_samples)
                fold_res[name].append(r)
                print(f"fold {k + 1}/{n_folds} {name:13s} " +
                      "  ".join(f"{m}={r[m]:.3f}" for m in ("rmse", "cos_mean", "top1", "energy_score")))
        results["cv"] = {name: _summarise(fr, metrics) for name, fr in fold_res.items()}

    # --- 3. final model on the full development set, scored on the test set --
    tr, va = _holdout(dev, val_frac, groups, seed)
    final = {}
    for name, make in candidates.items():
        final[name] = _fit_one(X, Y, tr, va, make, n_components)
        r = final[name].evaluate(X[test], Y[test], n_samples)
        results["test"][name] = {m: r[m] for m in metrics if m in r}

    _print_main_report(results, metrics)
    return final["cfm"], results


def _print_main_report(results, metrics):
    names = list(results["test"])
    w = max(len(m) for m in metrics) + 2
    if results["cv"]:
        print("\nCross-validation (mean ± std over folds)")
        print("metric".ljust(w) + "".join(n.rjust(22) for n in names))
        for m in metrics:
            cells = []
            for n in names:
                v = results["cv"][n].get(m)
                cells.append((f"{v[0]:.4f} ± {v[1]:.4f}" if v else "-").rjust(22))
            print(m.ljust(w) + "".join(cells))
    print("\nHeld-out test set")
    print("metric".ljust(w) + "".join(n.rjust(22) for n in names))
    for m in metrics:
        cells = [(f"{results['test'][n][m]:.4f}" if m in results["test"][n] else "-").rjust(22)
                 for n in names]
        print(m.ljust(w) + "".join(cells))


# ----------------------------------------------------------------------------
# Synthetic data for testing the pipeline
# ----------------------------------------------------------------------------
def make_synthetic_data(n=6000, img_dim=128, soap_dim=300, latent=8, seed=0) -> dict:
    """Toy data where the image is ambiguous about the structure.

    The image only sees |s| for half the latent structure variables, so one
    image matches several SOAPs — the multimodal case flow matching is for.
    """
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((n, latent))
    h = latent // 2
    vis = np.concatenate([s[:, :h], np.abs(s[:, h:])], 1)
    A = rng.standard_normal((latent, img_dim)) / np.sqrt(latent)
    B = rng.standard_normal((latent, soap_dim)) / np.sqrt(latent)
    img = np.tanh(vis @ A) + 0.05 * rng.standard_normal((n, img_dim))
    soap = np.log1p(np.exp(s @ B))  # softplus: non-negative like SOAP power spectra
    return {IMG_KEY: img.astype(np.float32), SOAP_KEY: soap.astype(np.float32)}