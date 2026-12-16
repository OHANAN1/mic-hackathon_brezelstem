"""Can a second, tilted view measure z? Self-contained feasibility test.

Atoms of a dataset structure are projected along the optic axis (0 deg) and along an
axis tilted by theta about the y axis, rendered with the same Z^1.7 x probe model as
peak_analysis.py. A column of mean height z moves by z*sin(theta) in x, so
z_est = (x_tilt - x_0*cos(theta)) / sin(theta). This is MY renderer, not the dataset's
simulator: it tests how well z is measurable in principle. Assumes the tilt pivot is
the mid plane; with an unknown pivot z is known up to one constant per image.

    python -m scripts.simulate_tilt_z --px-size 0.1 --width-px 5 --n 20 --tilt 5 10 15
Use the px_size / fitted width from your summary.csv instead of these placeholders.
"""

import argparse
from itertools import product

import numpy as np
from ase.data import atomic_numbers

from modules.peak_analysis import Z_EXPONENT, find_peaks, probe, truth_columns
from modules.progress import bar, say, stage

DATASET = "knc6/microscopygpt-c2db-stem"


def tile(truth, fov):
    L = truth.lattice
    n = int(np.ceil(fov / np.linalg.norm(L, axis=1).min())) + 2
    cells = np.array(list(product(range(-n, n + 1), repeat=2))) @ L
    axy, aZ, ah, cxy, czw = [], [], [], [], []
    for xy, els, zs in zip(truth.xy, truth.elements, truth.z):
        w = np.array([atomic_numbers[e] ** Z_EXPONENT for e in els])
        cxy.append(xy + cells)
        czw.append(np.full(len(cells), (w * np.array(zs)).sum() / w.sum()))  # intensity-weighted
        for e, h in zip(els, zs):
            axy.append(xy + cells)
            aZ.append(np.full(len(cells), atomic_numbers[e]))
            ah.append(np.full(len(cells), h))
    return tuple(np.concatenate(a) for a in (axy, aZ, ah, cxy, czw))


def render(xy, Zn, shape, px, width, fov, noise, rng):
    H, W = shape
    img = np.zeros(shape)
    r = int(np.ceil(4 * width))
    col = (xy[:, 0] + fov / 2) / px
    row = (xy[:, 1] + fov / 2) / px
    for c, rw, a in zip(col, row, Zn**Z_EXPONENT):
        i0, j0 = int(round(rw)), int(round(c))
        ii = np.arange(max(i0 - r, 0), min(i0 + r + 1, H))
        jj = np.arange(max(j0 - r, 0), min(j0 + r + 1, W))
        if len(ii) and len(jj):
            R = np.hypot(ii[:, None] - rw, jj[None, :] - c)
            img[np.ix_(ii, jj)] += a * probe(R, width)
    if noise:
        img += rng.normal(0, noise * img.max(), shape)
    return img


def peaks_A(img, px, fov):
    pk = find_peaks(img)
    return pk.pos[:, 1] * px - fov / 2, pk.pos[:, 0] * px - fov / 2, pk.edge  # x, y, edge


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--px-size", type=float, required=True)
    p.add_argument("--width-px", type=float, default=5.0)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--tilt", type=float, nargs="+", default=[5, 10, 15])
    p.add_argument("--noise", type=float, default=0.0, help="relative to max intensity")
    p.add_argument("--tol", type=float, default=0.6, help="Angstrom, partner search")
    args = p.parse_args()

    from datasets import load_dataset

    stage(1, 2, "loading dataset")

    ds = load_dataset(DATASET, split="train").select_columns(["id", "answer"])
    ds = ds.shuffle(seed=0).select(range(args.n))
    px, fov, rng = args.px_size, args.size * args.px_size, np.random.default_rng(0)
    stats = {t: {"err": [], "base": []} for t in args.tilt}

    stage(2, 2, f"rendering and measuring {len(ds)} structures at tilts {args.tilt}")
    for row in bar(ds, "structures", total=len(ds)):
        try:
            axy, aZ, ah, cxy, czw = tile(truth_columns(row["answer"]), fov)
            img0 = render(axy, aZ, (args.size,) * 2, px, args.width_px, fov, args.noise, rng)
            x0, y0, e0 = peaks_A(img0, px, fov)
            d = np.hypot(x0[:, None] - cxy[None, :, 0], y0[:, None] - cxy[None, :, 1])
            j, dmin = d.argmin(1), d.min(1)
            for t in args.tilt:
                th = np.deg2rad(t)
                tilted = np.c_[axy[:, 0] * np.cos(th) + ah * np.sin(th), axy[:, 1]]
                imgt = render(tilted, aZ, (args.size,) * 2, px, args.width_px, fov, args.noise, rng)
                xt, yt, et = peaks_A(imgt, px, fov)
                ex = x0 * np.cos(th)
                dt = np.hypot(ex[:, None] - xt[None], y0[:, None] - yt[None])
                m, dtm = dt.argmin(1), dt.min(1)
                ok = ~e0 & (dmin < 0.3) & (dtm < args.tol) & ~et[m]
                z_est = (xt[m] - ex) / np.sin(th)
                stats[t]["err"] += list(np.abs(z_est - czw[j])[ok])
                stats[t]["base"] += list(np.abs(czw[j])[ok])
        except Exception as err:
            say(f"skip {row['id']}: {err!r}")

    print(f"\nz of a column = intensity-weighted mean height; {args.n} structures")
    print("tilt   columns   MAE(tilt) [A]   MAE(z=0) [A]   median(tilt)")
    for t, s in stats.items():
        if s["err"]:
            e, b = np.array(s["err"]), np.array(s["base"])
            print(f"{t:4.0f}   {len(e):7d}   {e.mean():13.3f}   {b.mean():12.3f}   {np.median(e):.3f}")


if __name__ == "__main__":
    main()