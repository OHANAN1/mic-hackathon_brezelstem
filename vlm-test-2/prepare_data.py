import argparse, json
from collections import Counter
import numpy as np
from datasets import load_dataset, DatasetDict
from pymatgen.core import Composition
from common import parse_structure
from features import stem_features, feature_text

DEFAULT_PROMPT = ("The chemical formula is {formula}. Generate atomic structure "
                  "description with lattice lengths, angles, coordinates, and atom types.")
IMG_KEYS = ["image", "img", "stem_image"]
PROMPT_KEYS = ["prompt", "instruction", "question", "input"]
TARGET_KEYS = ["caption", "output", "answer", "response", "target", "text"]
ID_KEYS = ["id", "jid", "uid", "material_id"]

import datasets, features
datasets.disable_caching()
print(f"[features] REL_THR={features.REL_THR} PEAK_THR={features.PEAK_THR} "
      f"USE_COLUMNS={features.USE_COLUMNS}")

def _first(ex, keys):
    for k in keys:
        if ex.get(k) is not None:
            return ex[k]
    return None


def normalize(ex, idx, split):
    return {"id": f"{split}-{ex['id']}",
            "image": ex["image"].convert("RGB"),
            "prompt_base": ex["question"].strip(),
            "target": ex["answer"].strip()}

def calibrate(train):
    """Fit px->Angstrom on TRAIN labels only and report feature quality."""
    rows, all_ta = [], []
    for feat, tgt in zip(train["feat"], train["target"]):
        f, s = json.loads(feat), parse_structure(tgt)
        if not s:
            continue
        ta, tb = sorted(s["lengths"][:2])
        tg = s["angles"][2]
        all_ta.append(ta)
        if f.get("a_px"):
            rows.append((f["a_px"], f.get("b_px", np.nan), f.get("gamma", np.nan),
                         ta, tb, max(tg, 180 - tg)))
    all_ta = np.array(all_ta)
    if len(rows) < 20:
        print("WARNING: lattice found for too few images; using pixel units.")
        return None
    r = np.array(rows, float)
    ratio = r[:, 3] / r[:, 0]
    lg = np.log(ratio)
    hist, edges = np.histogram(lg, bins=np.arange(lg.min(), lg.max() + 0.04, 0.02))
    k = int(hist.argmax())
    mode = float(np.exp(0.5 * (edges[k] + edges[k + 1])))
    scale = float(np.median(ratio[np.abs(ratio / mode - 1) < 0.05]))
    ok = np.abs(ratio / scale - 1) < 0.05

    print(f"[calibration] lattice found for {len(r)}/{len(all_ta)} images; "
          f"A/px mode={scale:.5f}; within 5% of mode: {100 * ok.mean():.1f}%")
    print("[calibration] ratio quantiles 5/25/50/75/95%:",
          np.round(np.percentile(ratio, [5, 25, 50, 75, 95]), 4))
    two = ~np.isnan(r[:, 1])
    ea = np.abs(r[:, 0] * scale - r[:, 3])
    print(f"[feature-only error] a: MAE={ea.mean():.3f} median={np.median(ea):.3f} A")
    if two.any():
        eb = np.abs(r[two, 1] * scale - r[two, 4])
        eg = np.abs(r[two, 2] - r[two, 5])
        print(f"[feature-only error] b: MAE={eb.mean():.3f} median={np.median(eb):.3f} A | "
              f"gamma: MAE={eg.mean():.1f} median={np.median(eg):.1f} deg "
              f"(both vectors found for {int(two.sum())} images)")
    print("[by true a]  range(A)     n  lattice%  a_within_5%  MAE_a")
    for lo, hi in [(0, 3.5), (3.5, 5), (5, 7), (7, 99)]:
        n_all = int(((all_ta >= lo) & (all_ta < hi)).sum())
        m = (r[:, 3] >= lo) & (r[:, 3] < hi)
        if n_all == 0:
            continue
        w5 = 100 * ok[m].mean() if m.any() else float("nan")
        mae = ea[m].mean() if m.any() else float("nan")
        print(f"            {lo:4.1f}-{hi:<4.1f} {n_all:5d} {100 * m.sum() / n_all:8.1f} "
              f"{w5:11.1f} {mae:7.3f}")
    if ok.mean() < 0.5:
        print("WARNING: no dominant A/px scale; falling back to pixel units.")
        return None
    return scale

def add_prompts(d, scale, seed):
    texts = [feature_text(json.loads(f), scale) for f in d["feat"]]
    perm = np.random.default_rng(seed).permutation(len(texts))
    join = lambda p, t: p + ("\n" + t if t else "")

    def fn(ex, i):
        return {"prompt_ext": join(ex["prompt_base"], texts[i]),
                "prompt_shuf": join(ex["prompt_base"], texts[int(perm[i])])}

    return d.map(fn, with_indices=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="knc6/microscopygpt-c2db-stem")
    ap.add_argument("--out", default="data_prepared")
    ap.add_argument("--test_size", type=float, default=0.1)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--scale", type=float, default=0.0, help="force A/px (0 = calibrate)")
    ap.add_argument("--limit", type=int, default=0, help="debug: use first N rows")
    ap.add_argument("--num_proc", type=int, default=4)
    args = ap.parse_args()

    raw = load_dataset(args.dataset)
    print(raw)
    first = raw[list(raw.keys())[0]]
    print({k: (type(v).__name__, str(v)[:150]) for k, v in first[0].items()})

    if "test" in raw:
        parts = {"train": raw["train"], "test": raw["test"]}
    else:
        sp = first.train_test_split(test_size=args.test_size, seed=args.split_seed)
        parts = {"train": sp["train"], "test": sp["test"]}

    out = {}
    for name, d in parts.items():
        if args.limit:
            d = d.select(range(min(args.limit, len(d))))
        d = d.map(normalize, with_indices=True, fn_kwargs={"split": name},
                  remove_columns=d.column_names)
        d = d.map(lambda ex: {"feat": json.dumps(stem_features(ex["image"]))},
                  num_proc=args.num_proc)
        out[name] = d

    ok = np.mean([parse_structure(t) is not None for t in out["train"]["target"][:500]])
    print(f"targets parseable: {100 * ok:.1f}%  (if low, adapt parse_structure)")

    scale = calibrate(out["train"])
    if args.scale:
        scale = args.scale

    for name in out:
        out[name] = add_prompts(out[name], scale, seed=0)

    DatasetDict(out).save_to_disk(args.out)

    ex = out["train"][0]
    print("--- base prompt ---\n" + ex["prompt_base"])
    print("--- ext prompt ---\n" + ex["prompt_ext"])
    print("--- target ---\n" + ex["target"])
