# check_hint.py -- usage: uv run python check_hint.py data_final
import re, sys
import numpy as np, pandas as pd
from datasets import load_from_disk
from common import parse_structure

FULL = re.compile(r"lattice a=([\d.]+)A b=([\d.]+)A gamma=(\d+)")
ONE = re.compile(r"shortest lattice period=([\d.]+)A")
NAN = float("nan")


def area(a, b, g):
    return a * b * np.sin(np.radians(g))


def lattice_type(a, b, g):
    eq = abs(a - b) / max(a, b) < 0.02
    g = max(g, 180 - g)
    if eq and abs(g - 120) < 2:
        return "hexagonal"
    if eq and abs(g - 90) < 2:
        return "square"
    if abs(g - 90) < 2:
        return "rectangular"
    return "oblique/rhombic"


def area_class(r):
    if np.isnan(r):
        return "no full hint"
    if abs(r - 1) < 0.08:
        return "same area, different cell"
    k = int(round(r))
    if 2 <= k <= 6 and abs(r - k) / k < 0.08:
        return f"label cell = {k} x hint cell"
    if r < 0.92:
        return "hint cell larger than label"
    return "other"


rows = []
data = load_from_disk(sys.argv[1])
for split in data:
    ds = data[split]
    for rid, prompt, tgt in zip(ds["id"], ds["prompt_ext"], ds["target"]):
        s = parse_structure(tgt)
        if not s:
            continue
        la, lb, lg = s["lengths"][0], s["lengths"][1], s["angles"][2]
        ta, tb = sorted((la, lb))
        tg = max(lg, 180 - lg)
        r = {
            "split": split,
            "id": rid,
            "label_a": la,
            "label_b": lb,
            "label_gamma": lg,
            "type": lattice_type(la, lb, lg),
            "status": "none",
            "hint_a": NAN,
            "hint_b": NAN,
            "hint_gamma": NAN,
            "err_a": NAN,
            "err_b": NAN,
            "err_gamma": NAN,
            "rel_a": NAN,
            "rel_b": NAN,
            "area_ratio": NAN,
            "ok": False,
        }
        hint = prompt.splitlines()[-1]
        if "px" in hint and "lattice" in hint:
            sys.exit("Hints are in pixel units; this script expects Angstrom.")
        m, m1 = FULL.search(hint), ONE.search(hint)
        if m:
            ha, hb, hg = (float(x) for x in m.groups())
            r.update(
                status="full",
                hint_a=ha,
                hint_b=hb,
                hint_gamma=hg,
                err_a=abs(ha - ta),
                err_b=abs(hb - tb),
                err_gamma=abs(hg - tg),
                rel_a=abs(ha - ta) / ta,
                rel_b=abs(hb - tb) / tb,
                area_ratio=area(ta, tb, tg) / area(ha, hb, hg),
            )
            r["ok"] = r["rel_a"] < 0.05 and r["rel_b"] < 0.05 and r["err_gamma"] < 3
        elif m1:
            ha = float(m1.group(1))
            r.update(
                status="one period",
                hint_a=ha,
                err_a=abs(ha - ta),
                rel_a=abs(ha - ta) / ta,
            )
        rows.append(r)

df = pd.DataFrame(rows)
df["mismatch"] = [
    ("correct" if ok else area_class(ar)) for ok, ar in zip(df.ok, df.area_ratio)
]
df.to_csv("hint_check.csv", index=False)
pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)


def summary(g):
    f = g[g.status == "full"]
    n = len(g)
    return pd.Series(
        {
            "n": n,
            "full_hint_%": 100 * len(f) / n,
            "correct_%": 100 * f.ok.sum() / n,
            "a,b<2%_%": 100 * ((f.rel_a < 0.02) & (f.rel_b < 0.02)).sum() / n,
            "MAE_a": f.err_a.mean(),
            "med_a": f.err_a.median(),
            "MAE_b": f.err_b.mean(),
            "med_b": f.err_b.median(),
            "MAE_gamma": f.err_gamma.mean(),
            "med_gamma": f.err_gamma.median(),
        }
    )


def table(key):
    return pd.DataFrame({k: summary(g) for k, g in df.groupby(key, observed=True)}).T


print("=== hint status (count) ===")
print(pd.crosstab(df.split, df.status).to_string())

print("\n=== by split (percentages are of ALL structures; errors on full hints) ===")
t = table("split")
t.loc["all"] = summary(df)
print(t.to_string())

print("\n=== by lattice type of the label ===")
print(table("type").to_string())

df["a_range"] = pd.cut(
    df[["label_a", "label_b"]].min(axis=1),
    [0, 3.5, 5, 7, 99],
    labels=["<3.5 A", "3.5-5 A", "5-7 A", ">7 A"],
)
print("\n=== by size of the shorter label axis ===")
print(table("a_range").to_string())

print("\n=== what happens when the hint is not correct (count per split) ===")
print(pd.crosstab(df.mismatch, df.split, margins=True).to_string())

print(
    "\n=== label convention (how often the label differs from the hint's ordering) ==="
)
print(
    f"label has a > b: {100 * (df.label_a > df.label_b + 1e-9).mean():.1f}%   "
    f"label has gamma < 90: {100 * (df.label_gamma < 90).mean():.1f}%"
)

print("\n=== ten mismatch examples ===")
cols = [
    "split",
    "id",
    "label_a",
    "label_b",
    "label_gamma",
    "hint_a",
    "hint_b",
    "hint_gamma",
    "area_ratio",
    "mismatch",
]
print(df[(df.status == "full") & ~df.ok][cols].head(10).to_string(index=False))

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = df[df.status == "full"]
    lab = {
        "a": np.minimum(f.label_a, f.label_b),
        "b": np.maximum(f.label_a, f.label_b),
        "gamma": np.maximum(f.label_gamma, 180 - f.label_gamma),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, k, unit in zip(axes, ["a", "b", "gamma"], ["Å", "Å", "°"]):
        for split, c in [("train", "tab:blue"), ("test", "tab:red")]:
            sel = (f.split == split).to_numpy()
            ax.scatter(
                lab[k][sel], f[f"hint_{k}"][sel], s=6, alpha=0.4, color=c, label=split
            )
        lo, hi = min(lab[k].min(), f[f"hint_{k}"].min()), max(
            lab[k].max(), f[f"hint_{k}"].max()
        )
        ax.plot([lo, hi], [lo, hi], color="black", lw=0.8)
        ax.set_xlabel(f"label {k} ({unit})")
        ax.set_ylabel(f"hint {k} ({unit})")
        ax.legend()
    fig.tight_layout()
    fig.savefig("hint_check.png", dpi=180)
    print("\nwrote hint_check.png")
except ImportError:
    print("\n(matplotlib not installed; skipped the plot)")
print("wrote hint_check.csv")
