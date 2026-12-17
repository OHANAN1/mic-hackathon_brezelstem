# show_lattice_examples.py
# usage: uv run python show_lattice_examples.py data_final            (auto-picks 3 examples)
#        uv run python show_lattice_examples.py data_final --idx 0 5 9
#        uv run python show_lattice_examples.py data_final --panels   (one file per panel)
# writes one PNG per example: lattice_examples_<idx>.png
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_from_disk
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
import features as F
from common import parse_structure

SCALE = 0.05  # A/px from calibration
PANEL_NAMES = ["maxima", "autocorr", "cell"]

plt.rcParams.update(
    {
        "font.size": 18,
        "axes.titlesize": 24,
        "axes.labelsize": 18,
        "figure.titlesize": 28,
    }
)


def zncc_map(a):
    """Same normalized autocorrelation as features.autocorr_lattice, kept for display."""
    H, W = a.shape
    s = (2 * H, 2 * W)
    one = np.ones_like(a)
    N = np.maximum(F._xcorr(one, one, s), 1e-9)
    Sx, Sy = F._xcorr(a, one, s), F._xcorr(one, a, s)
    num = F._xcorr(a, a, s) - Sx * Sy / N
    vx = np.maximum(F._xcorr(a * a, one, s) - Sx**2 / N, 0)
    vy = np.maximum(F._xcorr(one, a * a, s) - Sy**2 / N, 0)
    den = np.sqrt(vx * vy)
    z = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
    z[N < F.MIN_OVERLAP * H * W] = 0.0
    return z


def pick_examples(ds):
    want = {
        "hexagonal, hint matches label": None,
        "rectangular, hint matches label": None,
        "hint differs from label": None,
    }
    keys = list(want)
    for i, (feat, tgt) in enumerate(zip(ds["feat"], ds["target"])):
        f, s = json.loads(feat), parse_structure(tgt)
        if not s or not f.get("b_px"):
            continue
        ta, tb = sorted(s["lengths"][:2])
        ok = (
            abs(f["a_px"] * SCALE / ta - 1) < 0.05
            and abs(f["b_px"] * SCALE / tb - 1) < 0.05
        )
        if ok and abs(f["gamma"] - 120) < 3:
            k = keys[0]
        elif ok and abs(f["gamma"] - 90) < 3:
            k = keys[1]
        elif not ok:
            k = keys[2]
        else:
            continue
        if want[k] is None:
            want[k] = i
        if all(v is not None for v in want.values()):
            break
    return [(k, v) for k, v in want.items() if v is not None]


def draw(axs, ex):
    a = F._gray(ex["image"])
    H, W = a.shape
    u, v = F.autocorr_lattice(a)  # the pipeline's own result
    s = parse_structure(ex["target"])

    # --- panel 1: image + detected intensity maxima ---
    sm = ndi.gaussian_filter(a, 1.5)
    cols = peak_local_max(
        sm, min_distance=4, threshold_rel=F.PEAK_THR, exclude_border=False
    )
    axs[0].imshow(a, cmap="gray")
    if len(cols):
        b = sm[cols[:, 0], cols[:, 1]] / sm.max()
        for mask, col in [(b >= 0.3, "cyan"), (b < 0.3, "red")]:
            axs[0].scatter(
                cols[mask, 1],
                cols[mask, 0],
                s=110,
                facecolors="none",
                edgecolors=col,
                linewidths=1.8,
            )
    bar = 5 / SCALE
    axs[0].plot([10, 10 + bar], [H - 12, H - 12], color="white", lw=6)
    axs[0].text(
        10 + bar / 2,
        H - 18,
        "5 Å",
        color="white",
        fontsize=22,
        weight="bold",
        ha="center",
        va="bottom",
    )
    axs[0].set_title("Intensity maxima")

    # --- panel 2: autocorrelation + peaks + chosen vectors ---
    z = zncc_map(a)
    axs[1].imshow(z, cmap="viridis", extent=[-W, W, H, -H], vmin=-0.5, vmax=1.0)
    pk = peak_local_max(
        z, min_distance=3, threshold_abs=F.ABS_THR, exclude_border=False
    )
    pk = np.array([(y, x) for y, x in pk if (y - H) ** 2 + (x - W) ** 2 > 64])
    if len(pk):
        val = z[pk[:, 0], pk[:, 1]]
        acc = val >= F.REL_THR * val.max()
        axs[1].scatter(
            pk[~acc, 1] - W,
            pk[~acc, 0] - H,
            marker="x",
            s=70,
            color="lightgray",
            linewidths=1.5,
        )
        axs[1].scatter(
            pk[acc, 1] - W,
            pk[acc, 0] - H,
            s=120,
            facecolors="none",
            edgecolors="white",
            linewidths=1.8,
        )
    for vec, col, name in [(u, "red", "u"), (v, "orange", "v")]:
        if vec is not None:
            axs[1].annotate(
                "",
                xy=(vec[1], vec[0]),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=col, lw=3.5, mutation_scale=25),
            )
            axs[1].text(
                vec[1], vec[0], f" {name}", color=col, fontsize=26, weight="bold"
            )
    axs[1].set_xlim(-0.75 * W, 0.75 * W)
    axs[1].set_ylim(0.75 * H, -0.75 * H)
    axs[1].set_title("Autocorrelation")

    # --- panel 3: image + unit cell overlay ---
    axs[2].imshow(a, cmap="gray")
    txt = "no lattice detected"
    if u is not None and v is not None:
        o = np.array([H / 2, W / 2])
        if len(cols):
            bright = cols[sm[cols[:, 0], cols[:, 1]] >= 0.8 * sm.max()]
            if len(bright):
                o = bright[np.argmin(((bright - o) ** 2).sum(1))].astype(float)
        pts = [o + i * u + j * v for i in range(-8, 9) for j in range(-8, 9)]
        pts = np.array([p for p in pts if 0 <= p[0] < H and 0 <= p[1] < W])
        axs[2].scatter(
            pts[:, 1], pts[:, 0], marker="+", s=110, color="yellow", linewidths=1.8
        )
        cell = np.array([o, o + u, o + u + v, o + v, o])
        axs[2].plot(cell[:, 1], cell[:, 0], color="yellow", lw=3.5)
        la, lb = np.linalg.norm(u), np.linalg.norm(v)
        gam = np.degrees(np.arccos(np.clip(u @ v / (la * lb), -1, 1)))
        txt = f"detected: a={la * SCALE:.2f} Å, b={lb * SCALE:.2f} Å, γ={gam:.0f}°"
    elif u is not None:
        txt = f"detected: one period, {np.linalg.norm(u) * SCALE:.2f} Å"
    if s:
        txt += (
            f"\nlabel: a={s['lengths'][0]:.2f} Å, b={s['lengths'][1]:.2f} Å, "
            f"γ={s['angles'][2]:.0f}°"
        )
    axs[2].set_title("Detected unit cell")
    axs[2].set_xlabel(txt, labelpad=10)
    axs[2].set_xlim(0, W)
    axs[2].set_ylim(H, 0)

    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--idx", type=int, nargs="*", default=None)
    ap.add_argument("--out", default="lattice_examples.png")
    ap.add_argument(
        "--panels", action="store_true", help="save each panel as its own file"
    )
    args = ap.parse_args()
    out = Path(args.out)

    ds = load_from_disk(args.data)[args.split]
    chosen = [("user-selected", i) for i in args.idx] if args.idx else pick_examples(ds)

    for label, i in chosen:
        ex = ds[int(i)]
        formula = ex["id"].split("-")[1]
        print(f"index {i}: {ex['id']}  [{label}]")
        print("   ", ex["prompt_ext"].splitlines()[-1])

        if args.panels:
            figs, axs = zip(
                *[
                    plt.subplots(figsize=(7, 7.8), layout="constrained")
                    for _ in range(3)
                ]
            )
            draw(axs, ex)
            for fig, name in zip(figs, PANEL_NAMES):
                path = out.with_name(f"{out.stem}_{i}_{name}{out.suffix}")
                fig.savefig(path, dpi=200, bbox_inches="tight")
                plt.close(fig)
                print("wrote", path)
        else:
            fig, axs = plt.subplots(1, 3, figsize=(18, 7.2), layout="constrained")
            draw(axs, ex)
            fig.suptitle(formula, y=1.05, va="bottom")
            path = out.with_name(f"{out.stem}_{i}{out.suffix}")
            fig.savefig(path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print("wrote", path)
