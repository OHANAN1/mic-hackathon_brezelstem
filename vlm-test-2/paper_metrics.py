# paper_metrics.py -- usage: uv run python paper_metrics.py
import glob, json
import numpy as np, pandas as pd
from scipy.stats import entropy, wasserstein_distance
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from common import parse_structure
from evaluate import to_struct

BINS, EPS = 50, 1e-6
PAPER = pd.DataFrame({"KLD": {"a": 0.02, "b": 0.02, "gamma": 0.01,
                              "spacegroup": 0.52, "weight": 0.03},
                      "EMD": {"a": 0.69, "b": 0.72, "gamma": 1.94,
                              "spacegroup": 7.00, "weight": 1.69}})


def props(s):
    try:
        sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
    except Exception:
        sg = np.nan
    return {"a": s.lattice.a, "b": s.lattice.b, "gamma": s.lattice.gamma,
            "spacegroup": sg, "weight": float(s.composition.weight)}


def kld_emd(t, p):
    t, p = np.asarray(t, float), np.asarray(p, float)
    t, p = t[~np.isnan(t)], p[~np.isnan(p)]
    edges = np.linspace(min(t.min(), p.min()), max(t.max(), p.max()) + 1e-9, BINS + 1)
    ht = np.histogram(t, edges)[0] / len(t)
    hp = np.histogram(p, edges)[0] / len(p)
    return (entropy(ht + EPS, hp + EPS),            # KL(target || predicted)
            wasserstein_distance(t, p),             # EMD on raw values
            wasserstein_distance(100 * ht, 100 * hp))  # EMD on histogram heights (%)


rows = []
for path in sorted(glob.glob("preds/*_s*.jsonl")):
    name = path.split("/")[-1].replace(".jsonl", "")
    if name.startswith("_smoke"):
        continue
    T, P = [], []
    for line in open(path):
        r = json.loads(line)
        t = to_struct(parse_structure(r["target"]))
        p = to_struct(parse_structure(r["prediction"]))
        if t is None or p is None:
            continue
        T.append(props(t))
        P.append(props(p))
    T, P = pd.DataFrame(T), pd.DataFrame(P)
    for k in T.columns:
        kld, emd_v, emd_h = kld_emd(T[k], P[k])
        rows.append({"variant": name.rsplit("_s", 1)[0], "property": k,
                     "KLD": kld, "EMD_values": emd_v, "EMD_hist": emd_h})

pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)
df = pd.DataFrame(rows)
print("=== ours (mean over seeds) ===")
print(df.groupby(["property", "variant"])[["KLD", "EMD_values", "EMD_hist"]]
        .mean().unstack("variant").to_string())
print("\n=== paper, C2DB (Table 1) ===")
print(PAPER.to_string())
