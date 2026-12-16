"""Networks, losses and metrics for column graphs (see modules/column_graphs.py).

Elements are never classified over a fixed list. They are referred to by their
position in the formula table (sorted by Z, with Z-based features), so a formula
containing an element absent from the training data still works.

* ColumnGNN   : per column: number of atoms, z per slot, and per slot a pointer to a
                formula element. Trained with a flip-invariant loss.
* ColumnFlow  : flow matching over per-slot [z/zscale, normalised atomic number,
                occupancy]. The generated atomic number is snapped to the nearest
                formula element. Trained with random flip augmentation.
Plain PyTorch, no torch_geometric.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.column_graphs import CUTOFF, MAX_ATOMS
from modules.flow_matching import SinusoidalTime  # reuse of the existing time embedding

ZMEAN, ZSTD = 40.0, 20.0  # normalisation of the atomic-number channel in the flow


# ----------------------------------------------------------------------------- data
def load_graphs(path):
    data = torch.load(path, weights_only=False)
    samples = data["samples"]
    split = {k: [s for s in samples if s["split"] == k]
             for k in ("train", "val", "test", "unseen")}
    return data, split


def dims_of(data):
    s = data["samples"][0]
    return dict(n_x=s["x"].shape[1], n_g=len(s["g"]), n_f=s["form_feat"].shape[1],
                max_atoms=data["max_atoms"])


def by_rotation(samples, rotated: bool):
    return [s for s in samples if (s["rot_deg"] != 0) == rotated]


def report_splits(evaluate_fn, split, names=("val", "test", "unseen")):
    """evaluate_fn(list of samples) -> metrics, for original and rotated images apart."""
    res = {}
    for name in names:
        for tag, rot in (("orig", False), ("rot", True)):
            sub = by_rotation(split.get(name, []), rot)
            if sub:
                res[f"{name}/{tag}"] = evaluate_fn(sub)
    return res


def collate(samples, device="cpu"):
    node_keys = [k for k in ("x", "n", "mask", "el", "z", "el_f", "z_f") if k in samples[0]]
    acc = {k: [] for k in node_keys + ["edge_dist", "batch", "edge_index", "g",
                                       "form_Z", "form_feat"]}
    off = 0
    for i, s in enumerate(samples):
        K = len(s["x"])
        for k in node_keys + ["edge_dist", "g", "form_Z", "form_feat"]:
            acc[k].append(s[k])
        acc["edge_index"].append(s["edge_index"] + off)
        acc["batch"].append(torch.full((K,), i, dtype=torch.long))
        off += K
    out = {k: torch.cat(acc[k]) for k in node_keys + ["edge_dist", "batch"]}
    out["edge_index"] = torch.cat(acc["edge_index"], 1)
    for k in ("g", "form_Z", "form_feat"):
        out[k] = torch.stack(acc[k])
    out["form_mask"] = out["form_Z"] > 0
    out["n_graphs"] = len(samples)
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in out.items()}


def batches(samples, size, device, shuffle=False, seed=0):
    idx = np.random.default_rng(seed).permutation(len(samples)) if shuffle \
        else np.arange(len(samples))
    for i in range(0, len(idx), size):
        yield collate([samples[j] for j in idx[i : i + size]], device)


# --------------------------------------------------------------------------- layers
class RBF(nn.Module):
    def __init__(self, n=16, cutoff=CUTOFF):
        super().__init__()
        self.register_buffer("c", torch.linspace(0, cutoff, n))
        self.gamma = 0.5 / (cutoff / (n - 1)) ** 2

    def forward(self, d):
        return torch.exp(-self.gamma * (d[:, None] - self.c) ** 2)


class MPLayer(nn.Module):
    """Message passing over periodic edges + a mean-pooled graph context."""

    def __init__(self, h, n_rbf):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * h + n_rbf, h), nn.SiLU(), nn.Linear(h, h))
        self.upd = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h))
        self.ctx = nn.Linear(h, h)
        self.norm = nn.LayerNorm(h)

    def forward(self, h, ei, rbf, batch, n_graphs):
        src, dst = ei
        m = self.msg(torch.cat([h[dst], h[src], rbf], -1))
        agg = torch.zeros_like(h).index_add_(0, dst, m)
        h = self.norm(h + self.upd(torch.cat([h, agg], -1)))
        cnt = torch.zeros(n_graphs, device=h.device).index_add_(
            0, batch, torch.ones(len(batch), device=h.device))
        pool = torch.zeros(n_graphs, h.shape[1], device=h.device).index_add_(0, batch, h)
        return h + self.ctx(pool / cnt[:, None])[batch]


class Encoder(nn.Module):
    def __init__(self, n_x, n_g, n_f, hidden=128, layers=4, n_rbf=16,
                 extra_in=0, use_time=False):
        super().__init__()
        self.node = nn.Linear(n_x + extra_in, hidden)
        self.glob = nn.Sequential(nn.Linear(n_g, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.elem = nn.Sequential(nn.Linear(n_f, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.time = (nn.Sequential(SinusoidalTime(64), nn.Linear(64, hidden), nn.SiLU())
                     if use_time else None)
        self.rbf = RBF(n_rbf)
        self.layers = nn.ModuleList(MPLayer(hidden, n_rbf) for _ in range(layers))

    def forward(self, b, extra=None, t=None):
        fe = self.elem(b["form_feat"])  # (B, F, h): one embedding per formula element
        m = b["form_mask"][..., None].float()
        ctx = self.glob(b["g"]) + (fe * m).sum(1) / m.sum(1).clamp(min=1)
        if self.time is not None:
            ctx = ctx + self.time(t)
        x = b["x"] if extra is None else torch.cat([b["x"], extra], -1)
        h = self.node(x) + ctx[b["batch"]]
        rbf = self.rbf(b["edge_dist"])
        for layer in self.layers:
            h = layer(h, b["edge_index"], rbf, b["batch"], b["n_graphs"])
        return h


# -------------------------------------------------------------------- regression GNN
class ColumnGNN(nn.Module):
    def __init__(self, n_x, n_g, n_f, max_atoms=MAX_ATOMS, hidden=128, layers=4):
        super().__init__()
        self.A, self.d = max_atoms, hidden
        self.enc = Encoder(n_x, n_g, n_f, hidden, layers)
        self.n_head = nn.Linear(hidden, max_atoms)  # class k -> k+1 atoms
        self.z_head = nn.Linear(hidden, max_atoms)
        self.q_head = nn.Linear(hidden, max_atoms * hidden)  # slot queries
        self.key = nn.Sequential(nn.Linear(n_f, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, b):
        h = self.enc(b)
        q = self.q_head(h).view(-1, self.A, self.d)
        k = self.key(b["form_feat"])[b["batch"]]  # (N, F, d)
        logits = torch.einsum("nad,nfd->naf", q, k) / self.d**0.5
        logits = logits.masked_fill(~b["form_mask"][b["batch"]][:, None, :], -1e9)
        return {"n": self.n_head(h), "el": logits, "z": self.z_head(h)}


def _col_loss(out, n, el, z, mask, w_el, w_z):
    A = out["z"].shape[1]
    valid = (torch.arange(A, device=n.device)[None] < n[:, None]) & mask[:, None]
    ce = F.cross_entropy(out["el"].flatten(0, 1), el.clamp(min=0).flatten(),
                         reduction="none").view_as(valid)
    l_z = F.smooth_l1_loss(out["z"], z, reduction="none", beta=0.1)
    return w_el * (ce * valid).sum(1) + w_z * (l_z * valid).sum(1)


def flip_invariant_loss(out, b, w_n=1.0, w_el=1.0, w_z=3.0):
    """Per structure: min(loss of the structure, loss of its upside-down twin)."""
    G, batch, mask = b["n_graphs"], b["batch"], b["mask"]
    seg = lambda v: torch.zeros(G, device=v.device).index_add_(0, batch, v)
    cnt = seg(mask.float()).clamp(min=1)
    l_n = seg(F.cross_entropy(out["n"], (b["n"] - 1).clamp(min=0), reduction="none")
              * mask.float())
    lo = seg(_col_loss(out, b["n"], b["el"], b["z"], mask, w_el, w_z))
    lf = seg(_col_loss(out, b["n"], b["el_f"], b["z_f"], mask, w_el, w_z))
    return ((w_n * l_n + torch.minimum(lo, lf)) / cnt).mean()


@torch.no_grad()
def predict_gnn(model, b):
    """-> n (N,), element index into the formula table (N, A), z (N, A)."""
    out = model(b)
    return out["n"].argmax(-1) + 1, out["el"].argmax(-1), out["z"]


# ------------------------------------------------------------------------ flow model
class ColumnFlow(nn.Module):
    def __init__(self, n_x, n_g, n_f, max_atoms=MAX_ATOMS, hidden=192, layers=6,
                 zscale=2.0):
        super().__init__()
        self.A, self.zscale = max_atoms, zscale
        self.D = max_atoms * 3  # per slot: height, atomic number, occupancy
        self.enc = Encoder(n_x, n_g, n_f, hidden, layers, extra_in=self.D, use_time=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                  nn.SiLU(), nn.Linear(hidden, self.D))

    def forward(self, b, xt, t):  # t: (n_graphs,)
        return self.head(self.enc(b, extra=xt, t=t))


def build_x1(b, zscale, flip):
    """Flow target per column; flip: (n_graphs,) bool, True = upside-down twin."""
    f = flip[b["batch"]][:, None]
    idx = torch.where(f, b["el_f"], b["el"])
    z = torch.where(f, b["z_f"], b["z"])
    Zs = b["form_Z"][b["batch"][:, None], idx.clamp(min=0)].float()
    occ = idx >= 0
    zn = torch.where(occ, (Zs - ZMEAN) / ZSTD, torch.zeros_like(Zs))
    return torch.stack([z / zscale, zn, 2 * occ.float() - 1], -1).flatten(1)


def flow_loss(model, b):
    G, dev = b["n_graphs"], b["x"].device
    flip = torch.rand(G, device=dev) < 0.5
    x1 = build_x1(b, model.zscale, flip)
    x0 = torch.randn_like(x1)
    t = torch.sigmoid(torch.randn(G, device=dev))
    tn, m = t[b["batch"]][:, None], b["mask"][:, None]
    xt = torch.where(m, (1 - tn) * x0 + tn * x1, x0)  # unmatched columns stay noise
    se = ((model(b, xt, t) - (x1 - x0)) ** 2).mean(1)
    return (se * b["mask"].float()).sum() / b["mask"].sum().clamp(min=1)


@torch.no_grad()
def sample_flow(model, b, steps=50, seed=None):
    dev = b["x"].device
    gen = torch.Generator(device=dev).manual_seed(seed) if seed is not None else None
    x = torch.randn(len(b["x"]), model.D, device=dev, generator=gen)
    G = b["n_graphs"]
    for k in range(steps):  # Heun, as in modules/flow_matching.py
        t0, t1 = k / steps, (k + 1) / steps
        v0 = model(b, x, torch.full((G,), t0, device=dev))
        v1 = model(b, x + (t1 - t0) * v0, torch.full((G,), t1, device=dev))
        x = x + (t1 - t0) * 0.5 * (v0 + v1)
    return x


@torch.no_grad()
def decode_flow(model, x, b):
    """-> n (N,), element index into the formula table (N, A), z in Angstrom (N, A)."""
    N, A = x.shape[0], model.A
    x = x.view(N, A, 3)
    z = x[..., 0] * model.zscale
    Zp = x[..., 1] * ZSTD + ZMEAN  # generated (continuous) atomic number
    fz = b["form_Z"][b["batch"]].float()  # (N, F)
    valid = b["form_mask"][b["batch"]]
    d = (Zp[..., None] - fz[:, None, :]).abs().masked_fill(~valid[:, None, :], 1e9)
    idx = d.argmin(-1)  # snap to the nearest formula element
    n = torch.cumprod((x[..., 2] > 0).long(), dim=1).sum(1).clamp(min=1)
    return n, idx, z


# ------------------------------------------------------------------------- metrics
def score_graphs(n_pred, el_pred, z_pred, b):
    """Per-graph error sums. The structure is compared with the better of the two
    mirror images (the image cannot tell them apart). Elements and z are only scored
    in columns whose atom count was predicted correctly."""
    G, batch, mask = b["n_graphs"], b["batch"], b["mask"]
    A = z_pred.shape[1]
    ok = (n_pred == b["n"]) & mask
    valid = (torch.arange(A, device=n_pred.device)[None] < b["n"][:, None]) & ok[:, None]
    seg = lambda v: torch.zeros(G, device=v.device).index_add_(0, batch, v.float())

    def err(el_t, z_t):
        return (seg(((z_pred - z_t).abs() * valid).sum(1)),
                seg(((el_pred != el_t) & valid).sum(1)))

    zo, eo = err(b["el"], b["z"])
    zf, ef = err(b["el_f"], b["z_f"])
    use_f = zf < zo
    return {"cols": seg(mask), "n_ok": seg(ok), "atoms": seg(valid.sum(1)),
            "z_abs": torch.where(use_f, zf, zo), "el_wrong": torch.where(use_f, ef, eo),
            "z0_abs": seg((b["z"].abs() * valid).sum(1))}


def summarise(parts):
    tot = {k: float(sum(p[k].sum() for p in parts)) for k in parts[0]}
    atoms = max(tot["atoms"], 1.0)
    return {"n_acc": tot["n_ok"] / max(tot["cols"], 1.0),
            "el_acc": 1 - tot["el_wrong"] / atoms,
            "z_mae_A": tot["z_abs"] / atoms,
            "z_mae_if_all_zero_A": tot["z0_abs"] / atoms,
            "atoms_scored": int(tot["atoms"])}


def fmt(m):
    return "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                     for k, v in m.items())


# ---------------------------------------------------------------------- checkpoints
def save_checkpoint(path, kind, model, cfg):
    torch.save({"kind": kind, "state": model.state_dict(), "cfg": cfg}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cls = ColumnGNN if ck["kind"] == "gnn" else ColumnFlow
    model = cls(**ck["cfg"]).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck["kind"]
