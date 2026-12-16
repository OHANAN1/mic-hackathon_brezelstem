"""Per-image periodic column graphs for the 3D-from-2D networks.

One image -> one graph. Nodes: the atomic columns of one unit cell (from
peak_analysis.fit_columns). Edges: periodic in-plane neighbours within CUTOFF.
Training targets come from the `answer` structure, matched to the columns with
peak_analysis.match_to_truth.
"""

from __future__ import annotations

import hashlib
import json
import re
from itertools import product

import numpy as np
import torch

from modules.peak_analysis import (
    _nearest,
    find_lattice,
    find_peaks,
    fit_columns,
    load_image,
    match_to_truth,
    tile_columns,
    truth_columns,
)

MAX_ATOMS = 4  # atoms per column that the networks can represent
CUTOFF = 6.0  # Angstrom, edge cutoff


def material_id(row_id) -> str:
    return str(row_id).split("_")[0]


def split_of(material: str, val: float = 0.1, test: float = 0.1) -> str:
    """Deterministic split by material, so copies of one crystal stay together."""
    h = int(hashlib.md5(material.encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test else "val" if h < test + val else "train"


def formula_counts(question) -> dict:
    m = re.search(r"formula is ([A-Za-z0-9]+)", question or "")
    out: dict = {}
    if m:
        for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", m.group(1)):
            out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def composition_vector(counts: dict, vocab: list) -> np.ndarray:
    v = np.array([counts.get(e, 0) for e in vocab], dtype=float)
    return v / v.sum() if v.sum() > 0 else v


def periodic_edges(frac: np.ndarray, lat: np.ndarray, cutoff: float = CUTOFF):
    """All pairs (i -> j) with a lattice translation, closer than the cutoff."""
    area = abs(np.linalg.det(lat))
    spacing = area / np.linalg.norm(lat, axis=1).max()
    reach = int(np.ceil(cutoff / spacing)) + 1
    shifts = np.array(list(product(range(-reach, reach + 1), repeat=2)))
    d = frac[None, :, :] - frac[:, None, :]  # (K, K, 2): j - i
    vec = (d[:, :, None, :] + shifts[None, None]) @ lat  # (K, K, S, 2)
    r = np.linalg.norm(vec, axis=-1)
    i, j, s = np.nonzero((r > 1e-6) & (r < cutoff))
    return np.stack([i, j]).astype(np.int64), r[i, j, s].astype(np.float32)


def image_columns(img, min_distance: int = 7, rel_threshold: float = 0.03):
    pk = find_peaks(img, min_distance=min_distance, rel_threshold=rel_threshold)
    if len(pk) < 3:
        return None
    B = find_lattice(img, pk.pos)
    if B is None:
        return None
    return B, fit_columns(img, B)


def node_graph(B, cols, px: float, comp: np.ndarray) -> dict:
    """Network inputs. Only pixel size, the image and (optionally) the formula are used."""
    lat = B * px
    a, b = np.linalg.norm(lat, axis=1)
    cosg = float(lat[0] @ lat[1] / (a * b))
    area = abs(np.linalg.det(lat))
    amp = np.clip(cols.amplitude, 1e-3, None)
    x = np.stack([amp, np.log10(amp) / 3.0], axis=1)
    g = np.array(
        [a / 5, b / 5, cosg, area / 20, cols.width * px, cols.residual * 10, len(amp) / 8]
    )
    ei, ed = periodic_edges(cols.frac, lat)
    return dict(
        x=x, g=g, comp=comp, frac=np.asarray(cols.frac), lattice=lat,
        px=float(px), edge_index=ei, edge_dist=ed,
    )


def column_targets(B, cols, match, truth, vocab, tol: float = 0.4):
    """Per fitted column: number of atoms, elements and heights (bottom to top)."""
    index = {e: i for i, e in enumerate(vocab)}
    pos_px = ((cols.frac + cols.shift) % 1.0) @ B
    xy = pos_px @ match.M + match.t
    dist, tcol, _ = _nearest(xy, truth)
    keep = dist < tol
    for c in np.unique(tcol[keep]):  # one fitted column per true column
        idx = np.flatnonzero(keep & (tcol == c))
        best = idx[dist[idx].argmin()]
        keep[idx] = False
        keep[best] = True
    K = len(xy)
    n = np.zeros(K, np.int64)
    el = np.full((K, MAX_ATOMS), -1, np.int64)
    z = np.zeros((K, MAX_ATOMS))
    el_f, z_f = el.copy(), z.copy()
    for k in np.flatnonzero(keep):
        e, h = truth.elements[tcol[k]], truth.z[tcol[k]]
        m = len(e)
        if m > MAX_ATOMS:
            return None
        n[k] = m
        el[k, :m] = [index[s] for s in e]
        z[k, :m] = h
        el_f[k, :m] = el[k, :m][::-1]  # flipped structure: reversed order, negated z
        z_f[k, :m] = -z[k, :m][::-1]
    return dict(n=n, mask=keep, el=el, z=z, el_f=el_f, z_f=z_f)


def to_torch(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            if v.dtype.kind == "b":
                out[k] = torch.from_numpy(v)
            elif v.dtype.kind in "iu":
                out[k] = torch.from_numpy(v.astype(np.int64))
            else:
                out[k] = torch.from_numpy(v.astype(np.float32))
        else:
            out[k] = v
    return out


def build_sample(row: dict, vocab: list, px_size=None, tol=0.4, min_prec=0.8,
                 min_recall=0.8, min_distance=7, rel_threshold=0.03):
    """Training sample from one dataset row -> (sample | None, status)."""
    img = load_image(row["image"])
    found = image_columns(img, min_distance, rel_threshold)
    if found is None:
        return None, "no_lattice"
    B, cols = found
    truth = truth_columns(row["answer"])
    tiled = tile_columns(cols, B, img.shape)
    m = match_to_truth(tiled, B, truth, shape=img.shape, px_size=px_size)
    if m is None:
        return None, "no_match"
    if m.precision < min_prec or m.recall < min_recall:
        return None, "poor_match"
    counts = formula_counts(row.get("question"))
    px = px_size or m.px_size  # NOTE: matched pixel size is only known at training time
    s = node_graph(B, cols, px, composition_vector(counts, vocab))
    tg = column_targets(B, cols, m, truth, vocab, tol)
    if tg is None:
        return None, "too_many_atoms"
    s.update(tg)
    mat = material_id(row["id"])
    s.update(id=str(row["id"]), material=mat, split=split_of(mat),
             formula=json.dumps(counts), match_precision=float(m.precision),
             match_recall=float(m.recall))
    return to_torch(s), "ok"


def build_inference_graph(img, px_size: float, question: str, vocab: list):
    """Graph for a new image (no answer needed)."""
    found = image_columns(img)
    if found is None:
        return None
    B, cols = found
    counts = formula_counts(question)
    s = node_graph(B, cols, px_size, composition_vector(counts, vocab))
    s["formula"] = json.dumps(counts)
    return to_torch(s)