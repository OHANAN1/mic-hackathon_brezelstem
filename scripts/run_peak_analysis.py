"""Find atomic columns in the STEM images and compare them with the `answer` column.

Run from the repository root:
    python -m scripts.run_peak_analysis --limit 50 --plot 12
    python -m scripts.run_peak_analysis --input data/subsets/subset_00.parquet
    python -m scripts.run_peak_analysis --split test --workers 8 --px-size 0.1

Writes to --out (default out/peak_analysis):
    summary.csv       one row per image: lattice, pixel size, precision/recall/RMSD
    columns.parquet   one row per unit-cell column: NN inputs + true elements / heights
    *.png             overlays of the first --plot images and the worst matches
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd

from modules.peak_analysis import analyse
from modules.progress import bar, stage
from visualization.plot import plot_peak_overlay, plot_summary

DATASET = "knc6/microscopygpt-c2db-stem"


def run_row(row: dict, **kwargs) -> tuple[dict, list]:
    try:
        r = analyse(str(row["id"]), row["image"], row.get("answer"), **kwargs)
        return r["summary"], r["columns"]
    except Exception as err:  # one broken row must not stop a long run
        return {"id": str(row["id"]), "status": f"error: {err!r}"}, []


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", help="parquet file (default: load from Hugging Face)")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", default="out/peak_analysis")
    p.add_argument("--plot", type=int, default=8)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--px-size", type=float, help="Angstrom per pixel, if known")
    p.add_argument("--min-distance", type=int, default=7)
    p.add_argument("--rel-threshold", type=float, default=0.03)
    args = p.parse_args()

    stage(1, 3, "loading dataset")
    if args.input:
        df = pd.read_parquet(args.input)
    else:
        from datasets import Image, load_dataset

        ds = load_dataset(DATASET, split=args.split)
        ds = ds.cast_column("image", Image(decode=False))
        df = ds.to_pandas()
    if args.limit:  # random rows: neighbouring rows are often the same material
        df = df.sample(min(args.limit, len(df)), random_state=0)
    rows = df.to_dict(orient="records")

    kwargs = dict(
        px_size=args.px_size,
        min_distance=args.min_distance,
        rel_threshold=args.rel_threshold,
    )
    stage(2, 3, f"analysing {len(rows)} images ({args.workers} worker(s))")
    work = partial(run_row, **kwargs)
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(bar(pool.map(work, rows, chunksize=4), "peak analysis", len(rows)))
    else:
        results = []
        for row in bar(rows, "peak analysis"):
            results.append(work(row))

    stage(3, 3, "writing summary and overlay plots")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([s for s, _ in results])
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame([c for _, cols in results for c in cols]).to_parquet(
        out / "columns.parquet", index=False
    )
    print(summary["status"].value_counts().to_string())
    if "precision" in summary:
        keys = ["precision", "recall", "rmsd_A", "px_size"]
        print(summary[keys].describe().loc[["mean", "50%", "min", "max"]].round(3))
        plot_summary(summary, out / "summary.png")

    wanted = list(range(min(args.plot, len(rows))))
    if args.plot and "recall" in summary:
        worst = (summary["precision"] + summary["recall"]).nsmallest(4).index
        wanted += [i for i in worst if i not in wanted]
    for i in bar(wanted, "overlay plots"):
        r = analyse(str(rows[i]["id"]), rows[i]["image"], rows[i].get("answer"), **kwargs)
        plot_peak_overlay(r, out / f"{i:05d}_{str(rows[i]['id'])[:40]}.png")
    print(f"written to {out}/")


if __name__ == "__main__":
    main()
