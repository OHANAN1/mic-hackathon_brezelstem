"""Per-image periodic column graphs for the 3D-from-2D networks.

One image -> one graph. Nodes: the atomic columns of one unit cell (from
peak_analysis.fit_columns). Edges: periodic in-plane neighbours within CUTOFF.
Elements are described by atomic-number features of the formula (no vocabulary),
so unseen elements can be handled. Targets come from the `answer` structure.
"""

from __future__ import annotations

import hashlib
import json
import re
from itertools import product

import numpy as np
import torch
from ase.data import atomic_numbers, covalent_radii
from scipy import ndimage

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
MAX_FORM = 6  # distinct elements in a formula
N_ELEM_FEAT = 4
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
    return out if all(e in atomic_numbers for e in out) else {}


def element_features(Z: int, frac: float):
    z = Z / 50.0
    return [z, z**1.7, covalent_radii[Z] / 2.0, frac]


def formula_table(counts: dict):
    """-> (Z (MAX_FORM,), features (MAX_FORM, N_ELEM_FEAT)), sorted by Z, zero padded."""
    els = sorted(counts, key=lambda e: atomic_numbers[e])
    if not els or len(els) > MAX_FORM:
        return None
    tot = sum(counts.values())
    Zs = np.zeros(MAX_FORM, np.int64)
    feat = np.zeros((MAX_FORM, N_ELEM_FEAT))
    for i, e in enumerate(els):
        Zs[i] = atomic_numbers[e]
        feat[i] = element_features(Zs[i], counts[e] / tot)
    return Zs, feat


def rotate_crop(img: np.ndarray, deg: float) -> np.ndarray:
    """Rotate about the centre and keep the largest centred square without fill."""
    n = min(img.shape)
    r0, c0 = (img.shape[0] - n) // 2, (img.shape[1] - n) // 2
    rot = ndimage.rotate(img[r0 : r0 + n, c0 : c0 + n], deg, reshape=False,
                         order=3, mode="nearest")
    t = np.deg2rad(deg % 90.0)
    side = int(np.floor(n / (np.cos(t) + np.sin(t)))) - 2
    s = (n - side) // 2
    return rot[s : s + side, s : s + side]


def periodic_edges(frac: np.ndarray, lat: np.ndarray, cutoff: float = CUTOFF):
    """All pairs (i -> j) with a lattice translation, closer than the cutoff."""
    area = abs(np.linalg.det(lat))
    spacing = area / np.linalg.norm(lat, axis=1).max()
    reach = int(np.ceil(cutoff / spacing)) + 1
    shifts = np.array(list(product(range(-reach, reach + 1), repeat=2)))
    d = frac[None, :, :] - frac[:, None, :]
    vec = (d[:, :, None, :] + shifts[None, None]) @ lat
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


def node_graph(B, cols, px: float) -> dict:
    """Image-derived inputs (rotation invariant: amplitudes and distances only)."""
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
    return dict(x=x, g=g, frac=np.asarray(cols.frac), lattice=lat, px=float(px),
                edge_index=ei, edge_dist=ed)


def column_targets(B, cols, match, truth, form_Z, tol: float = 0.4):
    """Per fitted column: atom count, element (index into the formula table), heights."""
    index = {int(z): i for i, z in enumerate(form_Z) if z > 0}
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
            return None, "too_many_atoms"
        try:
            ids = [index[atomic_numbers[s]] for s in e]
        except KeyError:
            return None, "element_not_in_formula"
        n[k] = m
        el[k, :m] = ids
        z[k, :m] = h
        el_f[k, :m] = el[k, :m][::-1]  # flipped structure: reversed order, negated z
        z_f[k, :m] = -z[k, :m][::-1]
    return dict(n=n, mask=keep, el=el, z=z, el_f=el_f, z_f=z_f), "ok"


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


def build_sample(row: dict, px_size=None, tol=0.4, min_prec=0.8, min_recall=0.8,
                 min_distance=7, rel_threshold=0.03, rot_deg=0.0, holdout=()):
    """Training sample from one dataset row -> (sample | None, status)."""
    counts = formula_counts(row.get("question"))
    table = formula_table(counts)
    if table is None:
        return None, "bad_formula"
    form_Z, form_feat = table
    img = load_image(row["image"])
    if rot_deg:
        img = rotate_crop(img, rot_deg)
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
    tg, status = column_targets(B, cols, m, truth, form_Z, tol)
    if tg is None:
        return None, status
    px = px_size or m.px_size  # NOTE: matched pixel size is only known at training time
    s = node_graph(B, cols, px)
    s.update(tg)
    s.update(form_Z=form_Z, form_feat=form_feat)
    mat = material_id(row["id"])
    split = "unseen" if set(counts) & set(holdout) else split_of(mat)
    uid = str(row["id"]) + (f"@rot{rot_deg:.0f}" if rot_deg else "")
    s.update(id=uid, material=mat, split=split, rot_deg=float(rot_deg),
             formula=json.dumps(counts), match_precision=float(m.precision),
             match_recall=float(m.recall))
    return to_torch(s), "ok"


def build_inference_graph(img, px_size: float, question: str):
    """Graph for a new image of any orientation (no answer needed)."""
    counts = formula_counts(question)
    table = formula_table(counts)
    found = image_columns(img)
    if table is None or found is None:
        return None
    B, cols = found
    s = node_graph(B, cols, px_size)
    s.update(form_Z=table[0], form_feat=table[1])
    s["formula"] = json.dumps(counts)
    return to_torch(s)
