"""Build the column graphs (inputs + 3D targets) for all dataset images.

    python -m scripts.prepare_graphs --limit 300 --workers 16 --px-size 0.05 --rotations 2
    python -m scripts.prepare_graphs --workers 16 --px-size 0.05 --rotations 3 \
        --holdout-elements Te

--rotations R   adds R randomly rotated copies (0-360 deg) of every image, sent through
                the full pipeline (lattice finding, column fit, matching). Copies stay
                in the split of their material.
--holdout-elements   all materials containing these elements go to the split "unseen"
                (never trained on), to test generalisation to unseen elements.
Writes out/graphs/graphs.pt.
"""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modules.column_graphs import MAX_ATOMS, MAX_FORM, build_sample
from modules.progress import bar, say, stage

DATASET = "knc6/microscopygpt-c2db-stem"


def angles_for(row_id, n):
    seed = int(hashlib.md5(str(row_id).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    return [0.0] + [round(float(a), 1) for a in rng.uniform(0, 360, n)]


def run_row(row, rotations, **kw):
    out = []
    for deg in angles_for(row["id"], rotations):
        try:
            s, status = build_sample(row, rot_deg=deg, **kw)
        except Exception as err:
            s, status = None, f"error: {type(err).__name__}"
        out.append((s, status, deg))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", help="parquet file (default: Hugging Face)")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", default="out/graphs")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--px-size", type=float)
    p.add_argument("--rotations", type=int, default=0)
    p.add_argument("--holdout-elements", nargs="*", default=[])
    p.add_argument("--tol", type=float, default=0.4)
    p.add_argument("--min-prec", type=float, default=0.8)
    p.add_argument("--min-recall", type=float, default=0.8)
    p.add_argument("--min-distance", type=int, default=7)
    p.add_argument("--rel-threshold", type=float, default=0.03)
    args = p.parse_args()

    stage(1, 4, "loading dataset")
    if args.input:
        df = pd.read_parquet(args.input)
    else:
        from datasets import Image, load_dataset

        ds = load_dataset(DATASET, split=args.split).cast_column("image", Image(decode=False))
        df = ds.to_pandas()
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=0)
    say(f"{len(df)} rows, {args.rotations} rotated copies each")
    if args.px_size is None:
        say("WARNING: no --px-size; the matched pixel size (needs `answer`) is used "
            "as network input, which is not available at prediction time.")

    work = partial(run_row, rotations=args.rotations, px_size=args.px_size, tol=args.tol,
                   min_prec=args.min_prec, min_recall=args.min_recall,
                   min_distance=args.min_distance, rel_threshold=args.rel_threshold,
                   holdout=tuple(args.holdout_elements))
    rows = df.to_dict(orient="records")

    stage(2, 4, f"building graphs: {len(rows)} images x {1 + args.rotations} orientations, "
                f"{args.workers} worker(s)")
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(bar(pool.map(work, rows, chunksize=2), "images", len(rows)))
    else:
        results = [work(r) for r in bar(rows, "images")]

    stage(3, 4, "summary")
    flat = [r for rr in results for r in rr]
    for tag, rot in (("original", False), ("rotated", True)):
        st = Counter(status for _, status, deg in flat if (deg != 0) == rot)
        tot = sum(st.values())
        if tot:
            print(f"{tag}: {tot} tried, ok {st['ok'] / tot:.1%}  {dict(st)}")

    samples = [s for s, _, _ in flat if s is not None]
    for sp in ("train", "val", "test", "unseen"):
        part = [s for s in samples if s["split"] == sp]
        print(f"{sp}: {len(part)} samples, {len({s['material'] for s in part})} materials")
    if samples:
        k = np.array([len(s["x"]) for s in samples])
        print(f"columns per cell: min {k.min()}, median {np.median(k)}, max {k.max()}")
        px = np.array([s["px"] for s in samples])
        print(f"px used: min {px.min():.4f}, median {np.median(px):.4f}, max {px.max():.4f}")

    stage(4, 4, "saving")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"samples": samples, "max_atoms": MAX_ATOMS, "max_form": MAX_FORM,
                "px_size": args.px_size}, out / "graphs.pt")
    print(f"written to {out / 'graphs.pt'}")


if __name__ == "__main__":
    main()
