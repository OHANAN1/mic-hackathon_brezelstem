#!/usr/bin/env python
"""Conditional flow matching: STEM image features -> atomic (global SOAP) features.

Pipeline position
    extract_image_features.py   image  -> `image_features` (2048-d, keyed by `id`)
    flow_matching.py (this)     image_features -> SOAP descriptor (atomic features)
    perform_fucrimodo_inversion atomic features -> structure

Model
    Rectified-flow / conditional flow matching with an independent Gaussian prior:
        x0 ~ N(0, I),  x1 = (transformed) SOAP vector of the row,  t ~ U(0, 1)
        x_t = (1 - t) x0 + t x1,   train v(x_t, t, c) to match  x1 - x0
    c is the standardised image feature vector. Sampling integrates dx/dt = v from
    t=0 to 1 (Euler or midpoint), so one image gives as many SOAP samples as you like;
    their mean is the point prediction, their spread an uncertainty estimate.
    Optional condition dropout during training enables classifier-free guidance
    (`guidance` > 1 at sampling time).

Atomic features
    The `soap_descriptor` column of main.py's data dict (dscribe SOAP, average="outer",
    species = the subset's elements) is used as the target as it is. For sets without it,
    the same SOAP is computed from `atoms` / `answer` with main.py's settings (r_cut=10,
    n_max=4, l_max=4, sigma=0.5, periodic) or the soap_params you pass.
    Every row of one model must have the same descriptor length, i.e. one species list per
    model. The length grows with species^2 and fucrimodo is used with at most 12 species,
    so the intended flow is one model per subset of split_train_by_elements -n 12;
    max_species=12 is checked.

Subsets and the test set
    The subsets only split train. Each HF test row is routed to exactly one subset whose
    species contain all of its elements (most training rows with the same element set,
    then the largest subset) and is predicted by that model. Rows no subset covers are
    listed as uncovered. The HF train/test split itself is kept as it is.

Target transform (fit on train only, exactly invertible on the train span)
    centre -> PCA to k = min(n_train - 1, 512) components (lossless for the training
    data, since n_train points span at most n_train - 1 directions) -> one global scale.
    Predictions are mapped back to the full SOAP space. Use `target_components=None`
    for no PCA (only sensible for small species lists).

Splits
    Train on the given train data, evaluate on the given test data. No extra validation
    split. Nothing is selected on the test set.

Use (from main.py or any other file)
    from modules import flow_matching

    # data / test_data: main.py's dicts {"id", "atoms", "soap_descriptor", "image_features"}
    result = flow_matching.main(data, test_data, soap_params=soap_params,
                                out_dir="out/flow/subset_00", write_targets=True, epochs=300)
    result["models"]        # {"model": FlowMatchingModel}
    result["predictions"]   # DataFrame: id, model, soap_descriptor, soap_descriptor_std
    result["metrics"]       # test metrics next to two baselines

    # several subsets at once (one model each), test rows routed by their elements:
    result = flow_matching.main([data_00, data_01, ...], test_data, soap_params=soap_params)

    models = flow_matching.load_models("out/flow/subset_00")
    pred = flow_matching.predict(models, new_data)

    DataFrames with the same columns work too. Lower level: `train`,
    `FlowMatchingModel.predict/sample/save/load`, `soap_features`, `write_target_files`.

Outputs with out_dir (per model in out_dir/<name>/, or out_dir itself for one model):
model.pt, metrics.json, test_predictions.parquet, soap_<split>.npz (cache of the true SOAP
vectors), targets/<id>.json with write_targets. With several models out_dir also gets the
combined metrics.json and test_predictions.parquet.
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_COLUMN = "image_features"
TARGET_COLUMN = "soap_descriptor"                     # name used in main.py's data dict
TARGET_ALIASES = (TARGET_COLUMN, "atomic_features")   # accepted target column names

# same as main.py (dscribe SOAP), minus `species` (one fixed list per model)
SOAP_KWARGS = {"r_cut": 10.0, "n_max": 4, "l_max": 4, "sigma": 0.5, "periodic": True, "average": "outer"}


# ============================================================================ data
def _to_atoms(answer: str):
    try:
        from modules.export_ase import to_atoms          # run from repo root (python -m ...)
    except ImportError:
        from export_ase import to_atoms                  # run from inside modules/
    return to_atoms(answer, True)[0]                     # pbc as in export_ase.extract_ase_atoms


def answer_species(answer: str) -> set[str]:
    """Elements of an `answer` label ('a b c al be ga El x y z ...')."""
    body = answer.split("The miller index")[0].split()[6:]
    return set(body[0::4])


def sort_species(species) -> list[str]:
    from ase.data import atomic_numbers
    return sorted(set(species), key=lambda s: atomic_numbers[s])


def row_elements(df) -> list[set[str]] | None:
    """Element set of every row, from the `atoms` column (ase.Atoms) or the `answer` label."""
    if "atoms" in df:
        return [set(a.get_chemical_symbols()) for a in df["atoms"]]
    if "answer" in df:
        return [answer_species(a) for a in df["answer"]]
    return None


def target_column(df) -> str | None:
    return next((c for c in TARGET_ALIASES if c in df), None)


def soap_descriptor(species, soap_kwargs: dict | None = None):
    """fucrimodo GlobalSOAP (a dscribe SOAP wrapper; same feature layout as dscribe SOAP)."""
    from fucrimodo.customs.global_soap_target import GlobalSOAP
    kw = {k: v for k, v in {**SOAP_KWARGS, **(soap_kwargs or {})}.items() if k != "species"}
    return GlobalSOAP(**kw, species=list(species))


def soap_features(structures, species, soap_kwargs: dict | None = None, n_jobs: int = 1,
                  verbose: bool = True) -> np.ndarray:
    """dscribe SOAP (as in main.py) of each structure with one fixed species list -> (N, D) float32.

    structures: ase.Atoms objects or `answer` strings.
    """
    from dscribe.descriptors import SOAP
    kw = {k: v for k, v in {**SOAP_KWARGS, **(soap_kwargs or {})}.items() if k != "species"}
    soap = SOAP(**kw, species=list(species))
    atoms = [_to_atoms(a) if isinstance(a, str) else a for a in structures]
    t0 = time.time()
    out = np.empty((len(atoms), soap.get_number_of_features()), dtype=np.float32)
    step = 64
    for i in range(0, len(atoms), step):
        feats = soap.create(atoms[i:i + step], n_jobs=n_jobs)
        out[i:i + len(feats)] = np.asarray(feats, dtype=np.float32).reshape(len(feats), -1)
        if verbose:
            print(f"  SOAP {min(i + step, len(atoms))}/{len(atoms)}  ({time.time() - t0:.0f}s)", flush=True)
    return out


def is_column_dict(obj) -> bool:
    """main.py's data dict: {"id": [...], "atoms": [...], "soap_descriptor": array, "image_features": [...]}."""
    return isinstance(obj, dict) and IMAGE_COLUMN in obj


def read_table(src, columns=None):
    """parquet path / pandas DataFrame / column dict (main.py) / HF Dataset -> pandas DataFrame."""
    import pandas as pd
    if isinstance(src, (str, Path)):
        return pd.read_parquet(src, columns=columns)
    if is_column_dict(src):
        # one list entry per row, so 2D arrays (N, D) and ase.Atoms survive
        df = pd.DataFrame({k: list(v) for k, v in src.items()})
        return df if columns is None else df[columns]
    if isinstance(src, pd.DataFrame):
        return src if columns is None else src[columns]
    df = src.select_columns(columns).to_pandas() if columns else src.to_pandas()
    return df


def stack(col) -> np.ndarray:
    return np.stack([np.asarray(v, dtype=np.float32) for v in col])


def align(ids_a, ids_b) -> tuple[np.ndarray, np.ndarray]:
    """Indices (ia, ib) so that ids_a[ia] == ids_b[ib], in the order of ids_a (inner join on id)."""
    pos = {k: i for i, k in enumerate(ids_b)}
    if len(pos) != len(ids_b):
        raise ValueError("duplicate ids in atomic features")
    ia = [i for i, k in enumerate(ids_a) if k in pos]
    return np.asarray(ia, dtype=int), np.asarray([pos[ids_a[i]] for i in ia], dtype=int)


# ============================================================================ transforms
@dataclass
class Standardizer:
    """Per-dimension z-score (used for the image features)."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray, eps: float = 1e-6) -> "Standardizer":
        X = np.asarray(X, dtype=np.float64)
        return cls(X.mean(0).astype(np.float32), np.maximum(X.std(0), eps).astype(np.float32))

    def __call__(self, X):
        return ((np.asarray(X, dtype=np.float32) - self.mean) / self.std).astype(np.float32)


@dataclass
class TargetTransform:
    """centre -> optional PCA (k components) -> one global scale. Fit on train only."""
    mean: np.ndarray
    components: np.ndarray | None   # (k, D) orthonormal rows, or None
    scale: float

    @classmethod
    def fit(cls, Y: np.ndarray, n_components: int | str | None = "auto", max_components: int = 512):
        Y = np.asarray(Y, dtype=np.float64)
        mean = Y.mean(0)
        Yc = Y - mean
        comps = None
        if n_components is not None:
            k = min(len(Y) - 1, max_components) if n_components == "auto" else int(n_components)
            k = max(1, min(k, len(Y), Y.shape[1]))
            # SVD of the small Gram matrix: cheap even for D ~ 1e5
            G = Yc @ Yc.T
            w, U = np.linalg.eigh(G)
            order = np.argsort(w)[::-1][:k]
            w, U = np.clip(w[order], 1e-30, None), U[:, order]
            comps = (U.T @ Yc) / np.sqrt(w)[:, None]                  # (k, D) orthonormal
            Z = Yc @ comps.T
        else:
            Z = Yc
        scale = float(np.sqrt((Z ** 2).mean()) + 1e-12)
        return cls(mean.astype(np.float32), None if comps is None else comps.astype(np.float32), scale)

    @property
    def dim(self) -> int:
        return len(self.mean) if self.components is None else len(self.components)

    def forward(self, Y):
        Z = np.asarray(Y, dtype=np.float32) - self.mean
        if self.components is not None:
            Z = Z @ self.components.T
        return (Z / self.scale).astype(np.float32)

    def inverse(self, Z):
        Z = np.asarray(Z, dtype=np.float32) * self.scale
        if self.components is not None:
            Z = Z @ self.components
        return (Z + self.mean).astype(np.float32)


# ============================================================================ network
def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half)
    a = 1000.0 * t[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.film = nn.Linear(hidden, 2 * hidden)    # condition (time + image) -> scale, shift
        self.mlp = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(2 * hidden, hidden))

    def forward(self, h, emb):
        s, b = self.film(emb).chunk(2, dim=1)
        return h + self.mlp(self.norm(h) * (1 + s) + b)


class VelocityNet(nn.Module):
    """v(x_t, t, c): residual MLP with FiLM conditioning on time and image features."""

    def __init__(self, x_dim: int, cond_dim: int, hidden: int = 512, n_blocks: int = 4,
                 t_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.t_dim = t_dim
        self.x_in = nn.Linear(x_dim, hidden)
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.c_mlp = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Dropout(dropout),
                                   nn.Linear(hidden, hidden))
        self.null_cond = nn.Parameter(torch.zeros(hidden))       # for condition dropout / CFG
        self.blocks = nn.ModuleList(ResBlock(hidden, dropout) for _ in range(n_blocks))
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, x_dim))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, x, t, c, drop_mask: torch.Tensor | None = None):
        ce = self.c_mlp(c)
        if drop_mask is not None:
            ce = torch.where(drop_mask[:, None], self.null_cond.expand_as(ce), ce)
        emb = F.silu(self.t_mlp(time_embedding(t, self.t_dim)) + ce)
        h = self.x_in(x)
        for blk in self.blocks:
            h = blk(h, emb)
        return self.out(h)


# ============================================================================ model
@dataclass
class FlowMatchingConfig:
    hidden: int = 512
    n_blocks: int = 4
    dropout: float = 0.1
    cond_dropout: float = 0.1          # prob. of training without the image (enables guidance)
    target_components: int | str | None = "auto"
    epochs: int = 300
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    ema: float = 0.999                 # EMA of weights used for sampling (0 = off)
    n_steps: int = 50                  # ODE steps at sampling
    solver: str = "midpoint"           # "euler" or "midpoint"
    n_samples: int = 16                # samples per image for the point prediction
    guidance: float = 1.0
    seed: int = 0
    device: str = "auto"
    log_every: int = 25


class FlowMatchingModel:
    """Network + feature transforms + metadata; predict() works in raw SOAP space."""

    def __init__(self, net: VelocityNet, cond_tf: Standardizer, target_tf: TargetTransform,
                 config: FlowMatchingConfig, meta: dict | None = None):
        self.net, self.cond_tf, self.target_tf, self.config = net, cond_tf, target_tf, config
        self.meta = meta or {}

    @property
    def device(self):
        return next(self.net.parameters()).device

    @torch.no_grad()
    def velocity(self, x, t, c, guidance: float):
        if guidance == 1.0:
            return self.net(x, t, c)
        drop = torch.ones(len(x), dtype=torch.bool, device=x.device)
        v_u = self.net(x, t, c, drop)
        v_c = self.net(x, t, c)
        return v_u + guidance * (v_c - v_u)

    @torch.no_grad()
    def sample(self, X_img, n_samples: int | None = None, n_steps: int | None = None,
               guidance: float | None = None, solver: str | None = None, seed: int | None = 0,
               batch_size: int = 1024) -> np.ndarray:
        """(n_samples, N, D) SOAP samples for N images."""
        cfg = self.config
        n_samples, n_steps = n_samples or cfg.n_samples, n_steps or cfg.n_steps
        guidance = cfg.guidance if guidance is None else guidance
        solver = solver or cfg.solver
        self.net.eval()
        dev = self.device
        g = torch.Generator(device="cpu")
        if seed is not None:
            g.manual_seed(seed)
        C = torch.from_numpy(self.cond_tf(X_img))
        N, d = len(C), self.target_tf.dim
        Cr = C.repeat(n_samples, 1)                                   # sample-major
        Z = torch.randn(len(Cr), d, generator=g)
        out = []
        for i in range(0, len(Cr), batch_size):
            x, c = Z[i:i + batch_size].to(dev), Cr[i:i + batch_size].to(dev)
            dt = 1.0 / n_steps
            for k in range(n_steps):
                t = torch.full((len(x),), k * dt, device=dev)
                v = self.velocity(x, t, c, guidance)
                if solver == "midpoint":
                    v = self.velocity(x + 0.5 * dt * v, t + 0.5 * dt, c, guidance)
                x = x + dt * v
            out.append(x.cpu())
        Zs = torch.cat(out).numpy().reshape(n_samples, N, d)
        return self.target_tf.inverse(Zs.reshape(-1, d)).reshape(n_samples, N, -1)

    def predict(self, X_img, n_samples: int | None = None, **kw) -> tuple[np.ndarray, np.ndarray]:
        """Mean and per-feature std of the SOAP samples, each (N, D)."""
        S = self.sample(X_img, n_samples=n_samples, **kw)
        return S.mean(0), S.std(0)

    # ---------------------------------------------------------------- io
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": dataclasses.asdict(self.config),
            "net_kwargs": self.meta.get("net_kwargs"),
            "state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()},
            "cond_tf": dataclasses.asdict(self.cond_tf),
            "target_tf": dataclasses.asdict(self.target_tf),
            "meta": self.meta,
        }, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "FlowMatchingModel":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = VelocityNet(**ck["net_kwargs"])
        net.load_state_dict(ck["state_dict"])
        return cls(net.to(device), Standardizer(**ck["cond_tf"]), TargetTransform(**ck["target_tf"]),
                   FlowMatchingConfig(**ck["config"]), ck["meta"])


def _pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _fm_loss(net, x1, c, cond_dropout: float, training: bool):
    x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), device=x1.device)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    drop = (torch.rand(len(x1), device=x1.device) < cond_dropout) if training and cond_dropout > 0 else None
    return F.mse_loss(net(xt, t, c, drop), x1 - x0)


def metrics(Y_true: np.ndarray, Y_pred: np.ndarray) -> dict:
    """Errors in raw SOAP space, averaged over rows."""
    Y_true, Y_pred = np.asarray(Y_true, np.float64), np.asarray(Y_pred, np.float64)
    err = Y_pred - Y_true
    nt = np.linalg.norm(Y_true, axis=1)
    cos = (Y_pred * Y_true).sum(1) / (np.linalg.norm(Y_pred, axis=1) * nt + 1e-12)
    return {"mse": float((err ** 2).mean()),
            "rel_l2": float((np.linalg.norm(err, axis=1) / (nt + 1e-12)).mean()),
            "cosine": float(cos.mean())}


def train(train_ids, X_train, Y_train, test_ids=None, X_test=None, Y_test=None,
          config: FlowMatchingConfig | None = None, meta: dict | None = None,
          verbose: bool = True) -> tuple[FlowMatchingModel, dict]:
    """Fit a flow matching model image_features -> atomic features. Returns (model, report)."""
    cfg = config or FlowMatchingConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = _pick_device(cfg.device)
    X_train, Y_train = np.asarray(X_train, np.float32), np.asarray(Y_train, np.float32)
    if len(X_train) != len(Y_train):
        raise ValueError("X_train and Y_train have different lengths")
    has_test = X_test is not None and Y_test is not None and len(X_test) > 0

    cond_tf = Standardizer.fit(X_train)
    target_tf = TargetTransform.fit(Y_train, cfg.target_components)
    C = torch.from_numpy(cond_tf(X_train)).to(dev)
    Z = torch.from_numpy(target_tf.forward(Y_train)).to(dev)
    if has_test:
        Ct = torch.from_numpy(cond_tf(X_test)).to(dev)
        Zt = torch.from_numpy(target_tf.forward(Y_test)).to(dev)

    net_kwargs = dict(x_dim=target_tf.dim, cond_dim=C.shape[1], hidden=cfg.hidden,
                      n_blocks=cfg.n_blocks, dropout=cfg.dropout)
    net = VelocityNet(**net_kwargs).to(dev)
    ema = VelocityNet(**net_kwargs).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(C) / cfg.batch_size))
    total = cfg.epochs * steps_per_epoch
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(            # linear warm-up, then cosine decay to 0
        opt, lambda k: (k + 1) / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, total - warm))))
    if verbose:
        n_par = sum(p.numel() for p in net.parameters())
        print(f"flow matching: {len(C)} train rows, image dim {C.shape[1]}, SOAP dim {Y_train.shape[1]} "
              f"-> latent dim {target_tf.dim}, {n_par / 1e6:.1f}M params, device {dev}", flush=True)

    history = []
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        perm = torch.randperm(len(C), device=dev)
        tot = 0.0
        for i in range(0, len(C), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            loss = _fm_loss(net, Z[idx], C[idx], cfg.cond_dropout, True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                d = cfg.ema if cfg.ema > 0 else 0.0
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(p, 1 - d)
            tot += loss.item() * len(idx)
        rec = {"epoch": epoch, "train_loss": tot / len(C)}
        if epoch % cfg.log_every == 0 or epoch == cfg.epochs:
            if has_test:  # monitoring only, never used for selection
                ema.eval()
                with torch.no_grad(), torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
                    torch.manual_seed(1234)
                    rec["test_loss"] = float(np.mean([_fm_loss(ema, Zt, Ct, 0, False).item() for _ in range(4)]))
            if verbose:
                print(f"  epoch {epoch:4d}  train {rec['train_loss']:.4f}"
                      + (f"  test {rec['test_loss']:.4f}" if "test_loss" in rec else "")
                      + f"  ({time.time() - t0:.0f}s)", flush=True)
        history.append(rec)

    model = FlowMatchingModel(ema if cfg.ema > 0 else net, cond_tf, target_tf, cfg,
                              {**(meta or {}), "net_kwargs": net_kwargs,
                               "train_ids": list(map(str, train_ids)), "soap_dim": int(Y_train.shape[1])})
    report = {"history": history, "n_train": len(C), "latent_dim": target_tf.dim,
              "seconds": round(time.time() - t0, 1)}
    if has_test:
        report.update(evaluate(model, X_test, Y_test, Y_train=Y_train, X_train=X_train))
        report["n_test"] = len(X_test)
        if verbose:
            for k in ("flow", "baseline_train_mean", "baseline_nearest_image"):
                print(f"  test {k:24s} " + "  ".join(f"{m} {v:.4g}" for m, v in report[k].items()))
    return model, report


_fit = train   # main() has an argument called `train`


def evaluate(model: FlowMatchingModel, X_test, Y_test, Y_train=None, X_train=None,
             n_samples: int | None = None) -> dict:
    """Test metrics of the flow (mean of samples) next to two baselines:
    the train-mean SOAP vector, and the SOAP vector of the nearest training image (cosine)."""
    Y_pred, Y_std = model.predict(X_test, n_samples=n_samples)
    out = {"flow": metrics(Y_test, Y_pred), "mean_sample_std": float(Y_std.mean())}
    if Y_train is not None:
        out["baseline_train_mean"] = metrics(Y_test, np.broadcast_to(np.mean(Y_train, 0), np.shape(Y_test)))
    if Y_train is not None and X_train is not None:
        a, b = model.cond_tf(X_test), model.cond_tf(X_train)
        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
        b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
        out["baseline_nearest_image"] = metrics(Y_test, np.asarray(Y_train)[(a @ b.T).argmax(1)])
    out["_pred"] = (Y_pred, Y_std)
    return out


# ============================================================================ fucrimodo targets
def write_target_files(out_dir, ids, Y_pred, species, soap_kwargs: dict | None = None,
                       present_threshold: float = 0.05) -> list[Path]:
    """One fucrimodo target json per row (same format as perform_fucrimodo_inversion.py writes).

    Predicted vectors are never exactly zero in the blocks of absent species, so the notes
    carry `estimated_species`: species whose (X, X) block norm is >= present_threshold
    times the largest one.
    """
    from fucrimodo.utils.target_file_parser import save_to_target_file
    soap = soap_descriptor(species, soap_kwargs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for sid, y in zip(ids, Y_pred):
        norms = {s: float(np.linalg.norm(y[soap.get_location((s, s))])) for s in species}
        top = max(norms.values()) or 1.0
        est = [s for s, v in sorted(norms.items(), key=lambda kv: -kv[1]) if v >= present_threshold * top]
        p = out_dir / (re.sub(r"[^\w.-]", "_", str(sid)) + ".json")
        save_to_target_file(np.asarray(y, np.float64), descriptor_name="GlobalSOAP",
                            descriptor_parameters=soap.get_init_params(), save_path=p,
                            additional_notes={"sample_id": str(sid), "source": "flow_matching prediction",
                                              "estimated_species": est, "species_block_norms": norms})
        paths.append(p)
    return paths


# ============================================================================ subsets / routing
MAX_SPECIES = 12   # fucrimodo limit per model: split_train_by_elements -n 12


def compositions(elements) -> dict[str, int]:
    """{'S Mo': n_rows, ...}: training rows per element set (stored in each model for routing)."""
    out: dict[str, int] = {}
    for el in elements:
        k = " ".join(sort_species(el))
        out[k] = out.get(k, 0) + 1
    return out


def route(elements, models: dict) -> list[str | None]:
    """Pick one model per row from the rows' element sets (see `row_elements`).

    models: name -> FlowMatchingModel (or a dict with keys species, compositions, n_train).
    A model can describe a row only if the row's elements are all in its species. Among those,
    take the one with the most training rows of exactly the same element set, then the one with
    the most training rows. None = no model covers the row.
    """
    info = {}
    for n, m in models.items():
        meta = m.meta if isinstance(m, FlowMatchingModel) else m
        info[n] = (set(meta["species"]), meta.get("compositions", {}), meta.get("n_train", 0))
    out = []
    for el in elements:
        el = answer_species(el) if isinstance(el, str) else set(el)
        key = " ".join(sort_species(el))
        cands = [n for n, (sp, _, _) in info.items() if el <= sp or not sp]
        out.append(max(cands, key=lambda n: (info[n][1].get(key, 0), info[n][2])) if cands else None)
    return out


def _named(data, default="model") -> dict:
    """One training set -> {default: df}; list -> {subset_00: ..}; dict of sets -> as is.

    A training set is a DataFrame, main.py's column dict, an HF Dataset or a parquet path.
    """
    import pandas as pd
    if isinstance(data, (str, Path)):
        return {Path(data).stem: read_table(data)}
    if is_column_dict(data) or isinstance(data, pd.DataFrame) or hasattr(data, "to_pandas"):
        return {default: read_table(data)}
    if isinstance(data, dict):
        return {str(k): read_table(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return {(Path(v).stem if isinstance(v, (str, Path)) else f"subset_{i:02d}"): read_table(v)
                for i, v in enumerate(data)}
    raise TypeError(f"cannot use {type(data).__name__} as training data")


def _summary_species(summary, names) -> dict[str, list[str]]:
    """summary.csv of split_train_by_elements (path or DataFrame) or {name or index: elements}."""
    if summary is None:
        return {}
    import pandas as pd
    if isinstance(summary, (str, Path)):
        summary = pd.read_csv(summary)
    if isinstance(summary, pd.DataFrame):
        summary = {int(r.subset): str(r.elements).split() for r in summary.itertuples()}
    out = {}
    for n in names:
        m = re.search(r"(\d+)$", n)
        for key in (n, int(m.group(1)) if m else None):
            if key in summary:
                v = summary[key]
                out[n] = sort_species(v.split() if isinstance(v, str) else v)
                break
    return out


# ============================================================================ pipeline
def _prepare(df, species, soap_kwargs, out_dir: Path | None, name: str, n_jobs=1, verbose=True):
    """-> ids, X_img, Y, row element sets, skipped_ids for one frame and one species list.

    Targets come from the `soap_descriptor` (or `atomic_features`) column if the frame has one,
    as main.py builds it. Otherwise SOAP is computed from `atoms` / `answer` with soap_kwargs
    (cached in out_dir/soap_<name>.npz when out_dir is given). Rows with elements outside
    `species` are skipped.
    """
    if IMAGE_COLUMN not in df:
        raise ValueError(f"{name}: no `{IMAGE_COLUMN}` column (run extract_image_features.main first)")
    df = df.reset_index(drop=True)
    ids = df["id"].astype(str).tolist()
    tcol = target_column(df)
    els = row_elements(df)
    if els is None and tcol is None:
        raise ValueError(f"{name}: needs a `{TARGET_COLUMN}` column, or `atoms` / `answer` to compute SOAP")
    keep = [i for i in range(len(df)) if els is None or not species or els[i] <= set(species)]
    keep_set = set(keep)
    skipped = [ids[i] for i in range(len(ids)) if i not in keep_set]
    sub = df.iloc[keep]
    ids = [ids[i] for i in keep]
    els = [els[i] for i in keep] if els is not None else []
    X = stack(sub[IMAGE_COLUMN]) if len(sub) else np.zeros((0, 0), np.float32)
    if not ids:
        return ids, X, None, els, skipped
    if tcol is not None:
        return ids, X, stack(sub[tcol]), els, skipped
    structures = sub["atoms"].tolist() if "atoms" in sub else sub["answer"].tolist()
    cache = out_dir / f"soap_{name}.npz" if out_dir is not None else None
    if cache is not None and cache.exists():
        z = np.load(cache, allow_pickle=False)
        if z["ids"].tolist() == ids and z["species"].tolist() == list(species):
            if verbose:
                print(f"{name}: SOAP from cache {cache}")
            return ids, X, z["Y"], els, skipped
    if verbose:
        print(f"{name}: computing SOAP for {len(ids)} rows ({len(species)} species)", flush=True)
    Y = soap_features(structures, species, soap_kwargs, n_jobs=n_jobs, verbose=verbose)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, ids=np.array(ids), species=np.array(species), Y=Y)
    return ids, X, Y, els, skipped


def main(train, test=None, *, summary=None, species=None, soap_params: dict | None = None,
         max_species: int = MAX_SPECIES, out_dir=None, write_targets: bool = False, n_jobs: int = 1,
         verbose: bool = True, config: FlowMatchingConfig | None = None, **config_kwargs) -> dict:
    """Train image_features -> SOAP descriptor flow models and predict the test set.

    train:   one training set, or a list / dict of them (e.g. one per split_train_by_elements
             subset; one model each, named subset_00, ... for a list, by key for a dict).
             A training set is main.py's data dict ({"id", "atoms", "soap_descriptor",
             "image_features"}), a DataFrame with the same columns, or a parquet path.
             `soap_descriptor` (or `atomic_features`) is used as the target as it is; without
             it SOAP is computed from `atoms` / `answer` with soap_params.
    test:    the same kind of set (one dict / DataFrame) or None. Each row is routed to one model
             whose species cover its elements (from `atoms` / `answer`); rows no model covers are
             returned in `test_uncovered`.
    summary: summary.csv of split_train_by_elements (path / DataFrame) or {name: elements}:
             species per model. Default: the elements in each training set (as main.py does).
    species: list of species (one model) or {name: species}, overrides summary.
    soap_params: the SOAP settings the descriptors were made with (main.py's soap_params; its
             `species` entry is ignored, species come per model). Stored with each model and
             used for write_targets and for computing missing descriptors. Default SOAP_KWARGS.
    max_species: refuse a model with more species (fucrimodo is used with <= 12).
    out_dir: if given, save per model out_dir/<name>/ (model.pt, metrics.json, SOAP cache,
             test_predictions.parquet, targets/<id>.json with write_targets) and the combined
             metrics.json / test_predictions.parquet in out_dir.
    config / config_kwargs: FlowMatchingConfig or its fields (epochs=..., hidden=..., ...).

    Returns {"models": {name: FlowMatchingModel}, "predictions": DataFrame (id, model,
             soap_descriptor, soap_descriptor_std) or None, "metrics": dict,
             "test_uncovered": [ids]}.
    """
    import pandas as pd
    cfg = config or FlowMatchingConfig(**config_kwargs)
    soap_kwargs = {k: v for k, v in {**SOAP_KWARGS, **(soap_params or {})}.items() if k != "species"}
    frames = _named(train)
    out_dir = Path(out_dir) if out_dir is not None else None

    if isinstance(species, (list, tuple, set)):
        if len(frames) != 1:
            raise ValueError("a species list needs a single training set; use {name: species}")
        species = {next(iter(frames)): list(species)}
    sp_map = {**_summary_species(summary, frames), **{k: sort_species(v) for k, v in (species or {}).items()}}
    model_species = {}
    for n, df in frames.items():
        els = row_elements(df)
        own = sort_species(set().union(set(), *els)) if els is not None else []
        sp = sp_map.get(n, own)
        if not set(own) <= set(sp):
            raise ValueError(f"{n}: rows contain elements outside its species {sp}")
        if len(sp) > max_species:
            raise ValueError(f"{n}: {len(sp)} species > max_species={max_species}; split the train set with "
                             f"split_train_by_elements -n {max_species}")
        model_species[n] = sp
        if verbose:
            print(f"{n}: {len(df)} train rows, species ({len(sp)}): {' '.join(sp) or 'unknown'}")

    models, reports, preds, train_data = {}, {}, [], {}
    for n, df in frames.items():
        if verbose and len(frames) > 1:
            print(f"\n===== {n}")
        mdir = None if out_dir is None else (out_dir / n if len(frames) > 1 else out_dir)
        ids, X, Y, els, skipped = _prepare(df, model_species[n], soap_kwargs, mdir, "train", n_jobs, verbose)
        model, rep = _fit(ids, X, Y, config=cfg, verbose=verbose,
                          meta={"name": n, "species": model_species[n], "soap_kwargs": soap_kwargs,
                                "compositions": compositions(els), "n_train": len(ids)})
        rep["train_skipped"] = skipped
        train_data[n] = (X, Y)
        models[n], reports[n] = model, rep
        if mdir is not None:
            model.save(mdir / "model.pt")

    owner = {}
    if test is not None:
        tdf = read_table(test).reset_index(drop=True)
        tids = tdf["id"].astype(str).tolist()
        tels = row_elements(tdf)
        if tels is None and len(models) > 1:
            raise ValueError("test rows need `atoms` or `answer` to be routed to a subset model")
        owner = dict(zip(tids, route(tels, models) if tels is not None else [next(iter(models))] * len(tids)))
        if verbose:
            print("test: " + ", ".join(f"{n} {sum(v == n for v in owner.values())}" for n in models)
                  + f", uncovered {sum(v is None for v in owner.values())}")
        for n, model in models.items():
            sub = tdf[[owner[i] == n for i in tids]]
            if not len(sub):
                continue
            mdir = None if out_dir is None else (out_dir / n if len(frames) > 1 else out_dir)
            ids, X, Y, _, _ = _prepare(sub, model.meta["species"], soap_kwargs, mdir, "test", n_jobs, verbose)
            if Y is not None and Y.shape[1] != model.meta["soap_dim"]:
                # test descriptors made with another species list (e.g. the test set's own):
                # recompute them with this model's species so they are comparable
                if verbose:
                    print(f"{n}: test {target_column(sub)} has length {Y.shape[1]}, model {model.meta['soap_dim']}"
                          f" -> recomputing with the model's species")
                ids, X, Y, _, _ = _prepare(sub.drop(columns=[c for c in TARGET_ALIASES if c in sub]),
                                           model.meta["species"], soap_kwargs, mdir, "test", n_jobs, verbose)
            Xtr, Ytr = train_data[n]
            ev = evaluate(model, X, Y, Y_train=Ytr, X_train=Xtr)
            Yp, Ys = ev.pop("_pred")
            ev["n_test"] = len(ids)
            reports[n].update(ev)
            if verbose:
                for k in ("flow", "baseline_train_mean", "baseline_nearest_image"):
                    print(f"  {n} test {k:24s} " + "  ".join(f"{m} {v:.4g}" for m, v in ev[k].items()))
            p = pd.DataFrame({"id": ids, "model": n, TARGET_COLUMN: list(Yp), TARGET_COLUMN + "_std": list(Ys)})
            preds.append(p)
            if mdir is not None:
                p.to_parquet(mdir / "test_predictions.parquet")
                if write_targets:
                    write_target_files(mdir / "targets", ids, Yp, model.meta["species"], soap_kwargs)

    metrics_all = {"models": {n: {k: v for k, v in r.items() if k != "history"} for n, r in reports.items()},
                   "test_uncovered": sorted(i for i, v in owner.items() if v is None)}
    tested = [r for r in reports.values() if "n_test" in r]
    if tested:
        nt = sum(r["n_test"] for r in tested)
        metrics_all["n_test"] = nt
        for key in ("flow", "baseline_train_mean", "baseline_nearest_image"):
            metrics_all[key] = {m: sum(r[key][m] * r["n_test"] for r in tested) / nt
                                for m in ("mse", "rel_l2", "cosine")}
        if verbose:
            print("\n===== test, all models (row-weighted)")
            for key in ("flow", "baseline_train_mean", "baseline_nearest_image"):
                print(f"  {key:24s} " + "  ".join(f"{m} {v:.4g}" for m, v in metrics_all[key].items()))
    predictions = pd.concat(preds, ignore_index=True) if preds else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for n, r in reports.items():
            d = out_dir / n if len(frames) > 1 else out_dir
            (d / "metrics.json").write_text(json.dumps({**r, "config": dataclasses.asdict(cfg)}, indent=1))
        if len(frames) > 1:
            (out_dir / "metrics.json").write_text(json.dumps(metrics_all, indent=1))
        if predictions is not None:
            predictions.to_parquet(out_dir / "test_predictions.parquet")
    return {"models": models, "predictions": predictions, "metrics": metrics_all,
            "test_uncovered": metrics_all["test_uncovered"]}


def predict(models, data, n_samples: int | None = None) -> "pd.DataFrame":
    """SOAP descriptors for new rows (main.py's data dict or a DataFrame with id, image_features
    and `atoms` / `answer` for routing).

    models: {name: FlowMatchingModel} (main()["models"] or load_models(out_dir)).
    Rows are routed like the test set in main(); rows no model covers are left out.
    Without `atoms` / `answer` (elements unknown) every row goes to every model.
    """
    import pandas as pd
    df = read_table(data).reset_index(drop=True)
    els = row_elements(df)
    owner = route(els, models) if els is not None else None
    out = []
    for n, m in models.items():
        sel = [o == n for o in owner] if owner is not None else [True] * len(df)
        sub = df[sel]
        if not len(sub):
            continue
        Yp, Ys = m.predict(stack(sub[IMAGE_COLUMN]), n_samples=n_samples)
        out.append(pd.DataFrame({"id": sub["id"].astype(str).tolist(), "model": n,
                                 TARGET_COLUMN: list(Yp), TARGET_COLUMN + "_std": list(Ys)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["id", "model", TARGET_COLUMN])


def load_models(out_dir, device: str = "cpu") -> dict:
    """{name: FlowMatchingModel} from an out_dir written by main()."""
    out_dir = Path(out_dir)
    paths = [out_dir / "model.pt"] if (out_dir / "model.pt").exists() else sorted(out_dir.glob("*/model.pt"))
    models = {}
    for p in paths:
        m = FlowMatchingModel.load(p, device)
        models[m.meta.get("name", p.parent.name)] = m
    return models
