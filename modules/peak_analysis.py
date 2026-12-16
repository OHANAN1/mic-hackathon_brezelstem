"""Atomic-column positions from STEM images, and comparison with the `answer` column.

Computation only (plots live in visualization/plot.py).

Pixel coordinates are always (row, col). Peak positions are 2D *projections*: one peak
is one atomic column, which may hold several atoms at different heights.

    peaks  = find_peaks(img)                  # sub-pixel positions + intensity features
    B      = find_lattice(img, peaks.pos)     # 2x2, rows = lattice vectors in px
    cols   = fit_columns(img, B)              # the columns of one unit cell
    truth  = truth_columns(answer)            # 2D projection of the `answer` structure
    tiled  = tile_columns(cols, B, img.shape) # fitted columns over the whole image
    match  = match_to_truth(tiled, B, truth)  # pixel size, rotation, shift, errors
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers
from ase.geometry import cellpar_to_cell
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from skimage.feature import peak_local_max

from modules.export_ase import parse_answer

Z_EXPONENT = 1.7  # exponent used by the simulator (MicroscopyGPT / jarvis STEMConv)


def load_image(entry) -> np.ndarray:
    """HF `image` entry (dict / bytes / path / PIL / array) -> float 2D array."""
    if isinstance(entry, dict):
        entry = entry.get("bytes") or entry.get("path")
    if isinstance(entry, (bytes, bytearray)):
        entry = Image.open(io.BytesIO(entry))
    elif isinstance(entry, (str, Path)):
        entry = Image.open(entry)
    if isinstance(entry, Image.Image) and entry.mode not in ("I", "I;16", "F", "L"):
        entry = entry.convert("L")
    arr = np.asarray(entry, dtype=float)
    return arr.mean(axis=-1) if arr.ndim == 3 else arr


# --------------------------------------------------------------------------- peaks
@dataclass
class Peaks:
    pos: np.ndarray  # (N, 2) sub-pixel (row, col)
    height: np.ndarray  # (N,) peak value above the local background
    flux: np.ndarray  # (N,) background-subtracted sum in a disc
    sigma: np.ndarray  # (N,) second-moment width in px
    edge: np.ndarray  # (N,) bool, too close to the border for reliable intensities

    def __len__(self):
        return len(self.pos)


def find_peaks(
    img: np.ndarray,
    min_distance: int = 7,
    smooth: float = 1.0,
    rel_threshold: float = 0.03,
    noise_factor: float = 4.0,
    edge: int = 8,
) -> Peaks:
    """Local maxima with sub-pixel refinement.

    min_distance  smallest column spacing in px
    rel_threshold weakest accepted column relative to the brightest (Z^1.7 contrast is
                  large: S next to W is ~0.07, so keep this low)
    noise_factor  a peak must also rise this many noise sigmas above its surroundings
    """
    sm = gaussian_filter(img, smooth)
    noise = 1.4826 * np.median(np.abs(img - sm))
    noise_sm = noise / max(2.0 * np.sqrt(np.pi) * smooth, 1.0)
    span = np.percentile(sm, 99.9) - np.percentile(sm, 1)
    thr = max(rel_threshold * span, noise_factor * noise_sm)

    cand = peak_local_max(sm, min_distance=min_distance, exclude_border=2)
    r = int(min_distance)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    dist = np.hypot(yy, xx)
    disc, ring = dist <= r, (dist <= r) & (dist > r - 1.5)
    padded = np.pad(sm, r, mode="reflect")

    pos, height, flux, sigma = [], [], [], []
    for i, j in cand:
        win = padded[i : i + 2 * r + 1, j : j + 2 * r + 1]
        bg = np.percentile(win[ring], 20)
        h = sm[i, j] - bg
        if h < thr:
            continue
        # quadratic sub-pixel refinement, one axis at a time
        off = []
        for m, c, p in (
            (sm[i - 1, j], sm[i, j], sm[i + 1, j]),
            (sm[i, j - 1], sm[i, j], sm[i, j + 1]),
        ):
            den = m - 2 * c + p
            off.append(float(np.clip(0.5 * (m - p) / den, -0.5, 0.5)) if den < 0 else 0)
        w = np.clip(win - bg, 0, None) * disc
        total = w.sum()
        pos.append((i + off[0], j + off[1]))
        height.append(h)
        flux.append(total)
        sigma.append(np.sqrt((w * dist**2).sum() / (2 * total)))

    pos = np.array(pos, dtype=float).reshape(-1, 2)
    limit = np.array(img.shape) - 1 - edge
    at_edge = ((pos < edge) | (pos > limit)).any(axis=1)
    return Peaks(
        pos, np.array(height), np.array(flux), np.array(sigma), np.array(at_edge)
    )


# --------------------------------------------------------------------------- lattice
def reduce_basis(B: np.ndarray) -> np.ndarray:
    """Gauss (2D Niggli-like) reduction: shortest vectors, angle in [60, 120] deg."""
    a, b = np.array(B, dtype=float)
    for _ in range(50):
        if a @ a > b @ b:
            a, b = b, a
        k = np.round((a @ b) / (a @ a))
        if k == 0:
            break
        b = b - k * a
    return np.array([a, b])


def find_lattice(
    img: np.ndarray, pos: np.ndarray, rel: float = 0.9
) -> np.ndarray | None:
    """2D lattice (rows = vectors, px) from the image autocorrelation, refined on peaks."""
    n, m = img.shape
    x = img - img.mean()
    shape = (2 * n, 2 * m)
    acf = np.fft.irfft2(np.abs(np.fft.rfft2(x, shape)) ** 2, shape)
    win = np.fft.irfft2(np.abs(np.fft.rfft2(np.ones_like(img), shape)) ** 2, shape)
    acf = np.fft.fftshift(acf / np.maximum(win, 1.0))
    acf = acf[n - n // 2 : n + n // 2 + 1, m - m // 2 : m + m // 2 + 1]
    centre = np.array([n // 2, m // 2])
    acf = acf / acf[tuple(centre)]

    lags = peak_local_max(acf, min_distance=4, exclude_border=1) - centre
    lags = lags[np.linalg.norm(lags, axis=1) > 5]
    if not len(lags):
        return None
    values = acf[tuple((lags + centre).T)]
    lags = lags[values >= rel * values.max()]
    lags = lags[np.argsort(np.linalg.norm(lags, axis=1))].astype(float)
    a = lags[0]
    for b in lags[1:]:
        cross = abs(a[0] * b[1] - a[1] * b[0])
        if cross > 0.3 * np.linalg.norm(a) * np.linalg.norm(b):
            break
    else:
        return None
    B = reduce_basis(np.array([a, b]))

    # least-squares refinement on all peak pairs separated by a lattice vector
    d = (pos[None, :, :] - pos[:, None, :]).reshape(-1, 2)
    for tol in (4.0, 2.0, 1.5):
        k = np.round(d @ np.linalg.inv(B))
        ok = (np.linalg.norm(d - k @ B, axis=1) < tol) & (np.abs(k).sum(axis=1) > 0)
        if ok.sum() < 4 or np.linalg.matrix_rank(k[ok]) < 2:
            break
        B = np.linalg.lstsq(k[ok], d[ok], rcond=None)[0]
    return reduce_basis(B)


@dataclass
class Columns:
    """The columns of one unit cell, brightest first. frac[0] is the origin."""

    frac: np.ndarray  # (K, 2) fractional coordinates in the 2D lattice
    amplitude: np.ndarray  # (K,) fitted intensity relative to the brightest column
    width: float  # fitted probe width in px (shared by all columns)
    shift: np.ndarray  # (2,) fractional position of the origin in the image
    residual: float  # rms misfit relative to the brightest column


def probe(r: np.ndarray, w: float) -> np.ndarray:
    """Probe shape of the simulator: Gaussian + 0.5 Lorentzian of width w, cut at 4w."""
    p = (np.exp(-(r**2) / (2 * w**2)) + 0.5 / (1 + (2 * r / w) ** 2)) / 1.5
    return np.where(r <= 4 * w, p, 0.0)


def average_cell(img: np.ndarray, B: np.ndarray, border: int = 8, bin_px: float = 1.0):
    """Average all unit cells. Returns (frac points, mean intensity, pixels per point)."""
    p = np.mgrid[border : img.shape[0] - border, border : img.shape[1] - border]
    p = p.reshape(2, -1).T
    frac = (p @ np.linalg.inv(B)) % 1.0
    n = np.maximum(np.ceil(np.linalg.norm(B, axis=1) / bin_px).astype(int), 4)
    ij = np.minimum((frac * n).astype(int), n - 1)
    flat = ij[:, 0] * n[1] + ij[:, 1]
    count = np.bincount(flat, minlength=n.prod())
    value = np.bincount(flat, img[tuple(p.T)], minlength=n.prod())
    used = count > 0
    centre = np.array([np.bincount(flat, frac[:, a], minlength=n.prod()) for a in (0, 1)])
    return (centre[:, used] / count[used]).T, value[used] / count[used], count[used]


def fit_columns(
    img: np.ndarray,
    B: np.ndarray,
    rel_threshold: float = 0.015,
    max_columns: int = 16,
) -> Columns:
    """Fit periodic probes to the averaged unit cell, adding one column at a time.

    Averaging suppresses noise, and fitting a known probe shape finds weak columns on
    the tails of strong ones and splits partly overlapping pairs.
    """
    points, data, count = average_cell(img, B)
    weight = np.sqrt(count / count.mean())
    scale = data.max() - data.min()
    data = (data - data.min()) / scale
    area = abs(np.linalg.det(B))
    reach = int(np.ceil(4 * 8 * np.linalg.norm(B, axis=1).max() / area)) + 1
    reach = min(reach, 4)
    images = np.array(list(product(range(-reach, reach + 1), repeat=2)))

    def model(x, k):
        f = x[: 2 * k].reshape(k, 2)
        amp, w, bg = x[2 * k : 3 * k], x[-2], x[-1]
        d = points[:, None] - f[None]
        d = (d - np.round(d))[:, :, None] - images[None, None]
        return bg + probe(np.linalg.norm(d @ B, axis=-1), w).sum(axis=2) @ amp

    f, amp, w, bg = np.empty((0, 2)), np.empty(0), 5.0, 0.0
    rms = np.sqrt(np.mean(data**2))
    best, best_rms, misses = None, np.inf, 0
    for k in range(1, max_columns + 1):
        x_now = np.r_[f.ravel(), amp, w, bg]
        res = data - (model(x_now, k - 1) if k > 1 else bg)
        # two starting points: the largest misfit anywhere (splits blurred pairs) and
        # the largest misfit away from known columns (finds weak, separate ones)
        starts = [res.argmax()]
        if k > 1:
            d = points[:, None] - f[None]
            away = np.linalg.norm((d - np.round(d)) @ B, axis=-1).min(axis=1) > 9
            if away.any():
                starts.append(np.flatnonzero(away)[res[away].argmax()])
        lo = np.r_[np.full(2 * k, -np.inf), np.zeros(k), 2.5, -0.5]
        hi = np.r_[np.full(2 * k, np.inf), np.full(k, 3.0), 8.0, 0.5]
        fits = [
            least_squares(
                lambda x: weight * (model(x, k) - data),
                np.clip(
                    np.r_[f.ravel(), points[i], amp, max(res[i], 0.02), w, bg], lo, hi
                ),
                bounds=(lo, hi),
                max_nfev=60,
                x_scale=np.r_[np.full(2 * k, 0.05), np.full(k, 0.2), 0.5, 0.05],
            )
            for i in starts
        ]
        # best physically sensible fit: no vanishing and no coinciding columns
        valid = None
        for sol in sorted(fits, key=lambda r: r.cost):
            f_new = sol.x[: 2 * k].reshape(k, 2) % 1.0
            amp_new = sol.x[2 * k : 3 * k]
            d = f_new[:, None] - f_new[None]
            sep = np.linalg.norm((d - np.round(d)) @ B, axis=-1) + 1e9 * np.eye(k)
            if amp_new.min() >= rel_threshold * amp_new.max() and sep.min() >= 4.0:
                valid = sol
                break
        if valid is None:
            break
        f = valid.x[: 2 * k].reshape(k, 2) % 1.0
        amp, w, bg = valid.x[2 * k : 3 * k], valid.x[-2], valid.x[-1]
        rms = np.sqrt(np.mean((model(valid.x, k) - data) ** 2))
        # equivalent weak columns only pay off together, so look one step ahead
        if rms < 0.9 * best_rms:
            best, best_rms, misses = (f, amp, w, rms), rms, 0
        else:
            misses += 1
        if misses == 2 or rms < 0.002:
            break

    f, amp, w, rms = best
    order = np.argsort(-amp)
    f, amp = f[order], amp[order]
    return Columns(
        (f - f[0]) % 1.0, amp / amp[0], float(w), f[0], float(rms / amp[0])
    )


def tile_columns(cols: Columns, B: np.ndarray, shape, edge: int = 8) -> Peaks:
    """Repeat the fitted columns over the whole field of view (noise-free peak list)."""
    corners = np.array(list(product((0, shape[0]), (0, shape[1]))), float)
    f = corners @ np.linalg.inv(B)
    lo, hi = np.floor(f.min(0)).astype(int) - 1, np.ceil(f.max(0)).astype(int) + 1
    cells = np.array(list(product(*(range(a, b + 1) for a, b in zip(lo, hi)))))
    frac = (cols.frac + cols.shift) % 1.0
    pos = ((frac[None] + cells[:, None]) @ B).reshape(-1, 2)
    amp = np.tile(cols.amplitude, len(cells))
    inside = ((pos >= 0) & (pos <= np.array(shape) - 1)).all(axis=1)
    pos, amp = pos[inside], amp[inside]
    at_edge = ((pos < edge) | (pos > np.array(shape) - 1 - edge)).any(axis=1)
    sigma = np.full(len(pos), cols.width)
    return Peaks(pos, amp, amp, sigma, at_edge)


# --------------------------------------------------------------------------- truth
@dataclass
class Truth:
    lattice: np.ndarray  # (2, 2) in-plane lattice in Angstrom (rows), reduced
    xy: np.ndarray  # (K, 2) column positions, Angstrom
    elements: list  # per column: element symbols, ordered by height
    z: list  # per column: heights in Angstrom relative to the mean atomic plane
    intensity: np.ndarray  # (K,) expected relative brightness
    cellpar: list
    n_atoms: int


def truth_columns(answer: str, merge: float = 0.3) -> Truth:
    """Project the 3D structure of an `answer` string along c onto atomic columns."""
    cellpar, symbols, scaled, _ = parse_answer(answer)
    cell = np.array(cellpar_to_cell(cellpar))
    A = reduce_basis(cell[:2, :2])

    # unwrap heights: cut the periodic c axis in its largest empty gap (the vacuum)
    fz = scaled[:, 2] % 1.0
    s = np.sort(fz)
    gaps = np.diff(np.append(s, s[0] + 1.0))
    cut = s[(gaps.argmax() + 1) % len(s)]
    z = ((fz - cut + 1e-6) % 1.0) * cell[2, 2]
    z -= z.mean()

    xy = scaled @ cell
    frac = (xy[:, :2] @ np.linalg.inv(A)) % 1.0
    free = np.ones(len(symbols), bool)
    pos, els, hs, inten = [], [], [], []
    for i in range(len(symbols)):
        if not free[i]:
            continue
        d = frac - frac[i]
        d -= np.round(d)
        grp = np.flatnonzero(free & (np.linalg.norm(d @ A, axis=1) < merge))
        free[grp] = False
        grp = grp[np.argsort(z[grp])]
        pos.append(((frac[i] + d[grp].mean(axis=0)) % 1.0) @ A)
        els.append([symbols[g] for g in grp])
        hs.append([round(float(z[g]), 3) for g in grp])
        # the simulator draws stacked atoms of the SAME element only once
        inten.append(sum(atomic_numbers[e] ** Z_EXPONENT for e in set(els[-1])))
    inten = np.array(inten)
    return Truth(A, np.array(pos), els, hs, inten / inten.max(), cellpar, len(symbols))


# --------------------------------------------------------------------------- matching
@dataclass
class Match:
    px_size: float  # Angstrom per pixel
    M: np.ndarray  # xy_Angstrom = (row, col) @ M + t
    t: np.ndarray
    column: np.ndarray  # (N,) truth column index of every peak, -1 = unmatched
    precision: float  # fraction of peaks that sit on a true column
    recall: float  # fraction of expected columns in the field of view that were found
    rmsd: float  # Angstrom, matched peaks only

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        return (xy - self.t) @ np.linalg.inv(self.M)


def _nearest(points: np.ndarray, truth: Truth):
    """For every point: (distance, column index, position of that periodic image)."""
    A = truth.lattice
    d = points[:, None, :] - truth.xy[None]
    f = d @ np.linalg.inv(A)
    d = (f - np.round(f)) @ A
    shifts = np.array(list(product((-1, 0, 1), repeat=2))) @ A
    d = d[:, :, None, :] + shifts
    r = np.linalg.norm(d, axis=-1)
    best = r.min(axis=2)
    col = best.argmin(axis=1)
    i = np.arange(len(points))
    vec = d[i, col, r[i, col].argmin(axis=1)]
    return best[i, col], col, points - vec


def _candidate_maps(B: np.ndarray, A: np.ndarray, px_size: float | None):
    """2x2 maps px -> Angstrom (scale + rotation/mirror) that send B onto a true lattice."""
    coef = (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2)
    vecs = np.array([c for c in product(coef, repeat=2) if c != (0, 0)]) @ A
    len_b = np.linalg.norm(B, axis=1)
    cos_b = B[0] @ B[1] / len_b.prod()
    len_v = np.linalg.norm(vecs, axis=1)
    px0 = len_v[:, None] / len_b[0]
    px1 = len_v[None, :] / len_b[1]
    cos_v = (vecs @ vecs.T) / np.outer(len_v, len_v)
    ok = (np.abs(px0 / px1 - 1) < 0.06) & (np.abs(cos_v - cos_b) < 0.07)
    lo, hi = (0.97 * px_size, 1.03 * px_size) if px_size else (0.04, 0.4)
    px = np.sqrt(px0 * px1)
    ok &= (px > lo) & (px < hi)
    Binv = np.linalg.inv(B)
    maps = {}
    for i, j in zip(*np.nonzero(ok)):
        u, s, vt = np.linalg.svd(Binv @ vecs[[i, j]])
        M = s.mean() * u @ vt  # nearest scaled orthogonal matrix
        maps[tuple(np.round(M / s.mean(), 2).ravel()) + (round(s.mean(), 3),)] = M
    return list(maps.values())


def _score(peaks: Peaks, shape, truth: Truth, M, t, tol):
    dist, col, _ = _nearest(peaks.pos @ M + t, truth)
    hit = dist < tol
    precision = hit.mean()

    # expected columns inside the field of view (away from the border)
    Minv = np.linalg.inv(M)
    corners = np.array(list(product((0, shape[0]), (0, shape[1]))), float) @ M + t
    f = corners @ np.linalg.inv(truth.lattice)
    lo, hi = np.floor(f.min(0)).astype(int) - 1, np.ceil(f.max(0)).astype(int) + 1
    cells = np.array(list(product(*(range(a, b + 1) for a, b in zip(lo, hi)))))
    xy = (truth.xy[None] + (cells @ truth.lattice)[:, None]).reshape(-1, 2)
    px = (xy - t) @ Minv
    inside = ((px > 8) & (px < np.array(shape) - 9)).all(axis=1)
    px = px[inside]
    if not len(px):
        return -1.0, precision, 0.0
    near = np.linalg.norm(px[:, None] - peaks.pos[None], axis=2).min(axis=1)
    recall = (near * np.sqrt(abs(np.linalg.det(M))) < tol).mean()

    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    corr = 0.0
    if hit.sum() > 2:
        a, b = np.log(peaks.height[hit]), np.log(truth.intensity[col[hit]])
        if a.std() > 1e-6 and b.std() > 1e-6:
            corr = np.corrcoef(a, b)[0, 1]
    rmsd = np.sqrt(np.mean(dist[hit] ** 2)) if hit.any() else tol
    return f1 + 0.2 * corr - 0.2 * rmsd, precision, recall


def match_to_truth(
    peaks: Peaks,
    B: np.ndarray,
    truth: Truth,
    shape=(256, 256),
    tol: float = 0.35,
    px_size: float | None = None,
) -> Match | None:
    """Find pixel size, orientation and shift that best explain the peaks by `truth`.

    tol: matching radius in Angstrom. px_size: fix (+-3 %) if known.
    """
    inner = np.flatnonzero(~peaks.edge)
    if len(inner) < 3:
        return None
    anchors = inner[np.argsort(-peaks.height[inner])][:2]
    sub = inner[np.linspace(0, len(inner) - 1, min(len(inner), 60)).astype(int)]

    coarse = []
    for M in _candidate_maps(B, truth.lattice, px_size):
        for k, col in product(anchors, range(len(truth.xy))):
            t = truth.xy[col] - peaks.pos[k] @ M
            dist, c, _ = _nearest(peaks.pos[sub] @ M + t, truth)
            hit = dist < tol
            agree = -np.abs(
                peaks.height[sub] / peaks.height[sub].max() - truth.intensity[c]
            )[hit].sum()
            coarse.append((hit.sum() + 0.2 * agree / len(sub), len(coarse), M, t))
    if not coarse:
        return None
    coarse.sort(key=lambda c: (-c[0], c[1]))

    best = None
    for _, _, M, t in coarse[:40]:
        for _ in range(3):  # similarity (Procrustes) refinement on the matched pairs
            dist, _, target = _nearest(peaks.pos @ M + t, truth)
            hit = (dist < tol) & ~peaks.edge
            if hit.sum() < 3:
                break
            p, q = peaks.pos[hit], target[hit]
            p0, q0 = p - p.mean(0), q - q.mean(0)
            u, s, vt = np.linalg.svd(p0.T @ q0)
            M = (s.sum() / (p0**2).sum()) * u @ vt
            t = q.mean(0) - p.mean(0) @ M
        score, precision, recall = _score(peaks, shape, truth, M, t, tol)
        if best is None or score > best[0]:
            best = (score, M, t, precision, recall)

    _, M, t, precision, recall = best
    dist, col, _ = _nearest(peaks.pos @ M + t, truth)
    hit = dist < tol
    return Match(
        px_size=float(np.sqrt(abs(np.linalg.det(M)))),
        M=M,
        t=t,
        column=np.where(hit, col, -1),
        precision=float(precision),
        recall=float(recall),
        rmsd=float(np.sqrt(np.mean(dist[hit] ** 2))) if hit.any() else float("nan"),
    )


def lattice_parameters(B: np.ndarray) -> tuple[float, float, float]:
    """(a, b, gamma in deg) of a 2x2 row basis."""
    a, b = np.linalg.norm(B, axis=1)
    gamma = np.degrees(np.arccos(np.clip(abs(B[0] @ B[1]) / (a * b), -1, 1)))
    return float(a), float(b), float(gamma)


# --------------------------------------------------------------------------- one sample
def analyse(sample_id, image, answer=None, px_size=None, **peak_kwargs) -> dict:
    """Full analysis of one dataset row. Returns summary, column rows and raw objects."""
    img = load_image(image)
    peaks = find_peaks(img, **peak_kwargs)
    summary = {"id": sample_id, "status": "ok", "n_peaks": len(peaks)}
    result = {"summary": summary, "columns": [], "img": img, "peaks": peaks}

    B = find_lattice(img, peaks.pos) if len(peaks) >= 4 else None
    if B is None:
        summary["status"] = "no lattice found"
        return result
    cols = fit_columns(img, B)
    tiled = tile_columns(cols, B, img.shape)
    a, b, gamma = lattice_parameters(B)
    summary.update(
        a_px=a,
        b_px=b,
        gamma_deg=gamma,
        n_columns=len(cols.frac),
        probe_px=cols.width,
        fit_residual=cols.residual,
    )
    result.update(lattice=B, fitted=tiled)

    result["columns"] = [
        {
            "id": sample_id,
            "column": k,
            "u": cols.frac[k, 0],
            "v": cols.frac[k, 1],
            "amplitude": cols.amplitude[k],
            "probe_px": cols.width,
            "fit_residual": cols.residual,
            "a_px": a,
            "b_px": b,
            "gamma_deg": gamma,
        }
        for k in range(len(cols.frac))
    ]
    if answer is None:
        return result

    try:
        truth = truth_columns(answer)
    except ValueError as err:
        summary["status"] = f"bad answer: {err}"
        return result
    match = match_to_truth(tiled, B, truth, img.shape, px_size=px_size)
    ta, tb, tg = lattice_parameters(truth.lattice)
    summary.update(
        true_a=ta,
        true_b=tb,
        true_gamma=tg,
        n_atoms=truth.n_atoms,
        n_true_columns=len(truth.xy),
        z_span=max(max(z) for z in truth.z) - min(min(z) for z in truth.z),
    )
    if match is None:
        summary["status"] = "no match"
        return result
    result.update(truth=truth, match=match)
    summary.update(
        px_size=match.px_size,
        precision=match.precision,
        recall=match.recall,
        rmsd_A=match.rmsd,
        a_A=a * match.px_size,
        b_A=b * match.px_size,
    )

    # label every detected unit-cell column with the true atoms (for NN training)
    for row in result["columns"]:
        xy = ((np.array([row["u"], row["v"]]) + cols.shift) % 1.0) @ B @ match.M + match.t
        dist, col, _ = _nearest(xy[None], truth)
        ok = dist[0] < 0.5
        row.update(
            px_size=match.px_size,
            elements=truth.elements[col[0]] if ok else [],
            z_A=truth.z[col[0]] if ok else [],
            xy_error_A=float(dist[0]),
        )
    return result
