import csv
import re
from collections import Counter

from datasets import load_dataset

DATASET = "knc6/microscopygpt-c2db-stem"
SPLITS = ["train", "test"]
TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def load_ids(split):
    return list(
        load_dataset(DATASET, split=split)["id"]
    )  # id column only, no image decoding


def parse_formula(row_id):
    """'Hf4I4S4-8bfbfea3fb65_1x1x1_001' -> {'Hf': 4, 'I': 4, 'S': 4}"""
    formula = row_id.split("-")[0]
    return {el: int(n) if n else 1 for el, n in TOKEN.findall(formula)}


def count_elements(parsed):
    """In how many rows does each element appear (once per row, however many atoms)?"""
    counts = Counter()
    for comp in parsed:
        for el in comp:
            counts[el] += 1
    return counts


def count_sizes(parsed):
    """How many rows have each total number of atoms (Se2W2 -> 4)?"""
    return Counter(sum(comp.values()) for comp in parsed)


def print_table(path, key_name, keys, columns, counts):
    print([key_name] + columns)
    for k in keys:
        print([k] + [counts[c][k] for c in columns])


def main():

    parsed = {s: [parse_formula(i) for i in load_ids(s)] for s in SPLITS}
    columns = SPLITS + ["combined"]

    elem = {s: count_elements(parsed[s]) for s in SPLITS}
    elem["combined"] = elem["train"] + elem["test"]
    size = {s: count_sizes(parsed[s]) for s in SPLITS}
    size["combined"] = size["train"] + size["test"]
    n_rows = {s: len(parsed[s]) for s in SPLITS}
    n_rows["combined"] = n_rows["train"] + n_rows["test"]

    elements = sorted(elem["combined"], key=lambda e: -elem["combined"][e])
    print("Results")
    print_table("element_counts.csv", "element", elements, columns, elem)
    print_table(
        "size_distribution.csv", "n_atoms", sorted(size["combined"]), columns, size
    )
    print("_____________________________________")
    print("Global Stats:")

    for c in columns:
        sizes = sorted(size[c])
        print(
            f"{c}: {n_rows[c]} rows, {len(elem[c])} distinct elements, "
            f"{sizes[0]}-{sizes[-1]} atoms per structure"
        )


if __name__ == "__main__":
    main()
