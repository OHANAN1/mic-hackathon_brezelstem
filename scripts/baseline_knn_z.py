"""Nearest-neighbour baseline: find the training structure with the most similar
columns and copy its atoms/elements/z (brightest column <-> brightest column).

    python -m scripts.baseline_knn_z --graphs out/graphs/graphs.pt

The GNN/flow models have to beat this. `z_mae_if_all_zero_A` is the error of putting
every atom on the middle plane, for scale.
"""

import argparse

import numpy as np
import torch

from modules.column_gnn import (collate, fmt, load_graphs, report_splits, score_graphs,
                                summarise)
from modules.progress import bar, say, stage


def descriptor(s, kmax=16):
    amp = np.sort(s["x"][:, 0].numpy())[::-1]
    v = np.zeros(kmax)
    v[: min(kmax, len(amp))] = amp[:kmax]
    return np.concatenate([v, s["g"][:4].numpy() * 2, s["form_feat"].numpy().ravel() * 2])


def copy_prediction(query, nb):
    K, A = len(query["x"]), nb["z"].shape[1]
    n_form = int((query["form_Z"] > 0).sum())
    n, el, z = torch.ones(K, dtype=torch.long), torch.zeros(K, A, dtype=torch.long), torch.zeros(K, A)
    qo = torch.argsort(query["x"][:, 0], descending=True).tolist()
    no = torch.argsort(nb["x"][:, 0], descending=True).tolist()
    for r, k in enumerate(qo):
        j = no[min(r, len(no) - 1)]
        if nb["mask"][j]:
            n[k], z[k] = nb["n"][j], nb["z"][j]
            el[k] = nb["el"][j].clamp(min=0, max=n_form - 1)
    return n, el, z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphs", default="out/graphs/graphs.pt")
    args = p.parse_args()

    stage(1, 3, "loading graphs")
    _, split = load_graphs(args.graphs)
    train = split["train"]
    say({k: len(v) for k, v in split.items()})

    stage(2, 3, f"indexing {len(train)} training structures")
    Xtr = np.stack([descriptor(s) for s in bar(train, "descriptors")])
    Ktr = np.array([len(s["x"]) for s in train])

    def evaluate(qs):
        parts = []
        starts = range(0, len(qs), 64)
        for i in bar(starts, f"kNN on {len(qs)} structures", total=len(starts), leave=False):
            chunk, preds = qs[i : i + 64], []
            for q in chunk:
                cand = np.flatnonzero(Ktr == len(q["x"]))
                if not len(cand):
                    cand = np.arange(len(train))
                j = cand[((Xtr[cand] - descriptor(q)) ** 2).sum(1).argmin()]
                preds.append(copy_prediction(q, train[j]))
            parts.append(score_graphs(*[torch.cat(t) for t in zip(*preds)], collate(chunk)))
        return summarise(parts)

    stage(3, 3, "evaluating")
    for name, m in report_splits(evaluate, split).items():
        say(f"[{name}] {fmt(m)}")


if __name__ == "__main__":
    main()
