"""Build the column graphs (inputs + 3D targets) for all dataset images.

    python -m scripts.prepare_graphs --limit 300 --workers 8 --px-size 0.1   # smoke test
    python -m scripts.prepare_graphs --workers 16 --px-size <from summary.csv>

Writes out/graphs/graphs.pt. Pass --px-size once you know it is constant: the
networks must not depend on a pixel size that is only known from `answer`.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase.data import atomic_numbers

from modules.column_graphs import MAX_ATOMS, build_sample
from modules.export_ase import parse_answer

DATASET = "knc6/microscopygpt-c2db-stem"


def run_row(row, vocab, **kw):
    try:
        return build_sample(row, vocab, **kw)
    except Exception as err:
        return None, f"error: {type(err).__name__}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", help="parquet file (default: Hugging Face)")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", default="out/graphs")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--px-size", type=float)
    p.add_argument("--tol", type=float, default=0.4)
    p.add_argument("--min-prec", type=float, default=0.8)
    p.add_argument("--min-recall", type=float, default=0.8)
    p.add_argument("--min-distance", type=int, default=7)
    p.add_argument("--rel-threshold", type=float, default=0.03)
    args = p.parse_args()

    if args.input:
        df = pd.read_parquet(args.input)
    else:
        from datasets import Image, load_dataset

        ds = load_dataset(DATASET, split=args.split).cast_column("image", Image(decode=False))
        df = ds.to_pandas()
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=0)

    vocab = sorted({str(s) for a in df["answer"] for s in parse_answer(a)[1]},
                   key=lambda e: atomic_numbers[e])
    print(f"{len(df)} rows, {len(vocab)} elements: {vocab}")
    if args.px_size is None:
        print("WARNING: no --px-size; the matched pixel size (needs `answer`) is used "
              "as network input, which is not available at prediction time.")

    work = partial(run_row, vocab=vocab, px_size=args.px_size, tol=args.tol,
                   min_prec=args.min_prec, min_recall=args.min_recall,
                   min_distance=args.min_distance, rel_threshold=args.rel_threshold)
    rows = df.to_dict(orient="records")
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(work, rows, chunksize=4))
    else:
        results = []
        for i, r in enumerate(rows, 1):
            results.append(work(r))
            print(f"\r{i}/{len(rows)}", end="", flush=True)
        print()

    samples = [s for s, _ in results if s is not None]
    print(Counter(st for _, st in results))
    for sp in ("train", "val", "test"):
        part = [s for s in samples if s["split"] == sp]
        print(f"{sp}: {len(part)} samples, {len({s['material'] for s in part})} materials")
    if samples:
        k = np.array([len(s["x"]) for s in samples])
        print(f"columns per cell: min {k.min()}, median {np.median(k)}, max {k.max()}")
        px = np.array([s["px"] for s in samples])
        print(f"px used: min {px.min():.4f}, median {np.median(px):.4f}, max {px.max():.4f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"samples": samples, "vocab": vocab, "max_atoms": MAX_ATOMS,
                "px_size": args.px_size}, out / "graphs.pt")
    print(f"written to {out / 'graphs.pt'}")


if __name__ == "__main__":
    main()