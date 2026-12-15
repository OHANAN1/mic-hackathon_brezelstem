import re
import csv
from collections import Counter
from datasets import load_dataset

DATASET = "knc6/microscopygpt-c2db-stem"
SPLITS = ["train", "test"]


def load_ids(split):
    ds = load_dataset(DATASET, split=split)
    return ds.remove_columns([c for c in ds.column_names if c != "id"])["id"]  # skips image decoding


def count_elements(ids):
    """Count in how many rows each element appears (once per row)."""
    counts = Counter()
    for i in ids:
        formula = i.split("-")[0]                                  # e.g. Hf4I4S4
        counts.update(set(re.findall(r"[A-Z][a-z]?", formula)))    # set() -> once per row
    return counts


ids = {s: load_ids(s) for s in SPLITS}
counts = {s: count_elements(ids[s]) for s in SPLITS}
counts["combined"] = counts["train"] + counts["test"]
n_rows = {s: len(ids[s]) for s in SPLITS}
n_rows["combined"] = n_rows["train"] + n_rows["test"]

columns = SPLITS + ["combined"]
elements = sorted(counts["combined"], key=lambda e: -counts["combined"][e])

with open("element_counts.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["element"] + columns)
    for e in elements:
        w.writerow([e] + [counts[c][e] for c in columns])

for c in columns:
    print(f"{c}: {n_rows[c]} rows, {len(counts[c])} distinct elements")