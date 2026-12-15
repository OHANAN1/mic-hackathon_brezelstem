import re
import csv
from collections import Counter
from datasets import load_dataset

ds = load_dataset("knc6/microscopygpt-c2db-stem", split="train")
ids = ds.remove_columns([c for c in ds.column_names if c != "id"])["id"]  # skips image decoding

n_rows = Counter()
for i in ids:
    formula = i.split("-")[0]                                  # e.g. Hf4I4S4
    n_rows.update(set(re.findall(r"[A-Z][a-z]?", formula)))    # set() -> once per row

with open("element_counts.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["element", "n_rows"])
    w.writerows(n_rows.most_common())

print("distinct elements:", len(n_rows))
print("rows:", len(ids))