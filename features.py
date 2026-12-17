import os
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max

MIN_OVERLAP, ABS_THR = 0.30, 0.70
REL_THR = float(os.environ.get("REL_THR", "0.99"))
PEAK_THR = float(os.environ.get("PEAK_THR", "0.04"))
USE_COLUMNS = os.environ.get("USE_COLUMNS", "0") == "1"


def _gray(img):
    a = np.asarray(img.convert("F"), dtype=np.float64)
    a = a - a.min()
    return a / a.max() if a.max() > 0 else a


def _refine(Z, y, x):
    """Parabolic sub-pixel refinement of a local maximum."""
    H, W = Z.shape
    if not (0 < y < H - 1 and 0 < x < W - 1):
        return float(y), float(x)

    def off(m, c, p):
        d = m - 2 * c + p
        return 0.0 if d >= 0 else float(np.clip(0.5 * (m - p) / d, -0.5, 0.5))

    return (y + off(Z[y - 1, x], Z[y, x], Z[y + 1, x]),
            x + off(Z[y, x - 1], Z[y, x], Z[y, x + 1]))


def _reduce(u, v):
    """Lagrange-Gauss reduction; convention |u| <= |v|, gamma >= 90."""
    for _ in range(100):
        if u @ u > v @ v:
            u, v = v, u
        m = round(float(u @ v) / float(u @ u))
        if m == 0:
            break
        v = v - m * u
    if u @ v > 0:
        v = -v
    return u, v


def _xcorr(f, g, s):
    """corr[d] = sum_x f(x) g(x+d), zero-padded, zero shift at the centre."""
    return np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(f, s)) * np.fft.rfft2(g, s), s))


def autocorr_lattice(a):
    """Lattice vectors (pixels, row/col) from peaks of the overlap-normalized
    autocorrelation. Returns (u, v), (u, None) or (None, None)."""
    H, W = a.shape
    s = (2 * H, 2 * W)
    one = np.ones_like(a)
    N = np.maximum(_xcorr(one, one, s), 1e-9)
    Sx, Sy = _xcorr(a, one, s), _xcorr(one, a, s)
    num = _xcorr(a, a, s) - Sx * Sy / N
    vx = np.maximum(_xcorr(a * a, one, s) - Sx ** 2 / N, 0)
    vy = np.maximum(_xcorr(one, a * a, s) - Sy ** 2 / N, 0)
    den = np.sqrt(vx * vy)
    z = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
    z[N < MIN_OVERLAP * H * W] = 0.0

    pk = peak_local_max(z, min_distance=3, threshold_abs=ABS_THR, exclude_border=False)
    pk = [(int(y), int(x)) for y, x in pk if (y - H) ** 2 + (x - W) ** 2 > 8 ** 2]
    if not pk:
        return None, None
    best = max(z[y, x] for y, x in pk)
    vecs = []
    for y, x in pk:
        if z[y, x] >= REL_THR * best:
            ry, rx = _refine(z, y, x)
            vecs.append(np.array([ry - H, rx - W]))
    vecs.sort(key=np.linalg.norm)
    u = vecs[0]
    for q in vecs[1:]:
        if abs(u[0] * q[1] - u[1] * q[0]) > 0.2 * np.linalg.norm(u) * np.linalg.norm(q):
            return _reduce(u, q)
    return u, None


def _cell_sites(pk, val, u, v):
    """Fold peak positions into the unit cell and merge equivalent ones.
    Returns relative brightness of each distinct column, brightest first."""
    M = np.array([u, v])
    fr = (pk @ np.linalg.inv(M)) % 1.0
    tol = max(4.0, 0.1 * np.linalg.norm(u))
    sites = []  # [frac, sum of intensities, count]
    for i in np.argsort(-val):
        for st in sites:
            d = fr[i] - st[0]
            d = d - np.round(d)
            if np.linalg.norm(d @ M) < tol:
                st[1] += float(val[i])
                st[2] += 1
                break
        else:
            sites.append([fr[i], float(val[i]), 1])
    nmax = max(st[2] for st in sites)
    keep = ([st[1] / st[2] for st in sites if st[2] >= max(2, 0.3 * nmax)]
            or [st[1] / st[2] for st in sites])
    top = max(keep)
    return sorted((float(b / top) for b in keep), reverse=True)


def _classes(v, gap=0.12, kmax=4):
    v = np.sort(v)[::-1]
    cuts = [0] + [i for i in range(1, len(v)) if v[i - 1] - v[i] > gap][:kmax - 1] + [len(v)]
    return [[float(v[i:j].mean()), float((j - i) / len(v))]
            for i, j in zip(cuts[:-1], cuts[1:])]


def stem_features(img):
    a = _gray(img)
    H, W = a.shape
    f = {}
    u, v = autocorr_lattice(a)
    if u is not None:
        f["a_px"] = float(np.linalg.norm(u))
    if v is not None:
        f["b_px"] = float(np.linalg.norm(v))
        cosg = float(np.clip(u @ v / (f["a_px"] * f["b_px"]), -1, 1))
        f["gamma"] = float(np.degrees(np.arccos(cosg)))
    s = ndi.gaussian_filter(a, 1.5)
    pk = peak_local_max(s, min_distance=4, threshold_rel=PEAK_THR, exclude_border=False)
    if len(pk) >= 2:
        val = s[pk[:, 0], pk[:, 1]]
        f["nn_px"] = float(np.median(cKDTree(pk).query(pk, k=2)[0][:, 1]))
        inner = ((pk[:, 0] >= 6) & (pk[:, 0] < H - 6) &
                 (pk[:, 1] >= 6) & (pk[:, 1] < W - 6))
        if v is not None and inner.any():
            f["sites"] = _cell_sites(pk[inner].astype(float), val[inner], u, v)
        else:
            f["classes"] = _classes(val / val.max())
    return f


def feature_text(f, scale=None):
    k, unit = (scale, "A") if scale else (1.0, "px")
    parts = []
    if f.get("b_px"):
        parts.append(f"lattice a={f['a_px'] * k:.2f}{unit} "
                     f"b={f['b_px'] * k:.2f}{unit} gamma={f['gamma']:.0f}")
    elif f.get("a_px"):
        parts.append(f"shortest lattice period={f['a_px'] * k:.2f}{unit}, "
                     f"second period not resolved")
    else:
        parts.append("no lattice period resolved within the image")
    if USE_COLUMNS:
        if f.get("sites"):
            b = f["sites"]
            parts.append(f"columns per cell={len(b)}, relative brightness "
                         + " ".join(f"{x:.2f}" for x in b[:8]) + (" ..." if len(b) > 8 else ""))
        if f.get("classes"):
            parts.append("column brightness (relative:fraction) "
                         + " ".join(f"{m:.2f}:{w:.2f}" for m, w in f["classes"]))
        if f.get("nn_px"):
            parts.append(f"nearest-column distance={f['nn_px'] * k:.2f}{unit}")
    return "Approximate measurements from image analysis: " + "; ".join(parts) + "."
