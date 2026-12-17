# usage: uv run python check_columns.py data_prepared_v2
import json, sys
import numpy as np
from datasets import load_from_disk
from common import parse_structure

SCALE = 0.05  # A/px, from calibration


def true_columns(s, tol=0.4):
    a, b = s["lengths"][:2]
    g = np.radians(s["angles"][2])
    M = np.array([[a, 0.0], [b * np.cos(g), b * np.sin(g)]])
    sites = []
    for x, y, _ in s["frac"]:
        p = np.array([x, y]) % 1.0
        for q in sites:
            d = p - q
            d = d - np.round(d)
            if np.linalg.norm(d @ M) < tol:
                break
        else:
            sites.append(p)
    return len(sites)


d = load_from_disk(sys.argv[1])["train"]
diff = []
for feat, tgt in zip(d["feat"], d["target"]):
    f, s = json.loads(feat), parse_structure(tgt)
    if not s or not f.get("sites"):
        continue
    a, b = s["lengths"][:2]
    area_t = a * b * np.sin(np.radians(s["angles"][2]))
    area_f = f["a_px"] * f["b_px"] * np.sin(np.radians(f["gamma"])) * SCALE ** 2
    if abs(area_f / area_t - 1) > 0.1:  # lattice hint wrong -> not a column test
        continue
    diff.append(len(f["sites"]) - true_columns(s))
diff = np.array(diff)
print(f"n={len(diff)}  exact={100 * (diff == 0).mean():.1f}%  "
      f"too many={100 * (diff > 0).mean():.1f}%  too few={100 * (diff < 0).mean():.1f}%")
