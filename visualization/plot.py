"""Plotting only; all computation happens in modules/."""

import matplotlib.pyplot as plt
import numpy as np


def plot_peak_overlay(result: dict, path=None):
    """Left: raw peaks and lattice. Right: fitted columns vs projected `answer`."""
    img, peaks = result["img"], result["peaks"]
    fitted = result.get("fitted", peaks)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax in axes:
        ax.imshow(img, cmap="gray")
        ax.set_xlim(-0.5, img.shape[1] - 0.5)
        ax.set_ylim(img.shape[0] - 0.5, -0.5)
        ax.set_axis_off()

    ax = axes[0]
    ax.plot(peaks.pos[:, 1], peaks.pos[:, 0], "+", color="#ff7f0e", ms=7)
    B = result.get("lattice")
    if B is not None:
        centre = np.array(img.shape) / 2
        o = peaks.pos[np.argmin(np.linalg.norm(peaks.pos - centre, axis=1))]
        cell = o + np.array([[0, 0], B[0], B[0] + B[1], B[1], [0, 0]])
        ax.plot(cell[:, 1], cell[:, 0], color="#2ca0ff", lw=1.5)
    ax.set_title(f"{len(peaks)} raw peaks")

    ax = axes[1]
    match, truth = result.get("match"), result.get("truth")
    if match is not None:
        n = int(2 * max(img.shape) * match.px_size / np.linalg.norm(truth.lattice[0]))
        k = np.arange(-n - 1, n + 2)
        cells = np.stack(np.meshgrid(k, k), -1).reshape(-1, 2) @ truth.lattice
        colors = plt.cm.tab10(np.arange(len(truth.xy)) % 10)
        for c, (xy, els) in enumerate(zip(truth.xy, truth.elements)):
            p = match.to_px(xy + cells)
            ax.scatter(
                p[:, 1],
                p[:, 0],
                s=60,
                facecolors="none",
                edgecolors=colors[c],
                label="+".join(els),
            )
        ax.plot(fitted.pos[:, 1], fitted.pos[:, 0], "+", color="white", ms=5)
        ax.legend(loc="upper right", fontsize=8, title="true column")
        ax.set_title(
            f"px={match.px_size:.3f} Å  P={match.precision:.2f}  "
            f"R={match.recall:.2f}  RMSD={match.rmsd:.3f} Å"
        )
    else:
        ax.set_title(result["summary"]["status"])
    fig.suptitle(result["summary"]["id"], fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig


def plot_summary(summary, path=None):
    """Histograms of the matching quality over the analysed rows (a DataFrame)."""
    keys = [("precision", ""), ("recall", ""), ("rmsd_A", "Å"), ("px_size", "Å/px")]
    keys = [k for k in keys if k[0] in summary.columns]
    fig, axes = plt.subplots(1, max(len(keys), 1), figsize=(3.4 * max(len(keys), 1), 3))
    for ax, (key, unit) in zip(np.atleast_1d(axes), keys):
        ax.hist(summary[key].dropna(), bins=30)
        ax.set_xlabel(f"{key} {unit}".strip())
    np.atleast_1d(axes)[0].set_ylabel("structures")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig
