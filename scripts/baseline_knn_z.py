"""Nearest-neighbour baseline: find the training structure with the most similar
columns and copy its atoms/elements/z (brightest column <-> brightest column).

    python -m scripts.baseline_knn_z --graphs out/graphs/graphs.pt [--no-formula]

The GNN/flow models have to beat this. `z_mae_if_all_zero_A` is the error of putting
every atom on the middle plane, for scale.
"""

import argparse

import numpy as np
import torch

from modules.column_gnn import collate, fmt, load_graphs, score_graphs, summarise


def descriptor(s, kmax=16, use_formula=True):
    amp = np.sort(s["x"][:, 0].numpy())[::-1]
    v = np.zeros(kmax)
    v[: min(kmax, len(amp))] = amp[:kmax]
    parts = [v, s["g"][:4].numpy() * 2]
    if use_formula:
        parts.append(s["comp"].numpy() * 2)
    return np.concatenate(parts)


def copy_prediction(query, nb):
    K, A = len(query["x"]), nb["z"].shape[1]
    n, el, z = torch.ones(K, dtype=torch.long), torch.zeros(K, A, dtype=torch.long), torch.zeros(K, A)
    qo = torch.argsort(query["x"][:, 0], descending=True).tolist()
    no = torch.argsort(nb["x"][:, 0], descending=True).tolist()
    for r, k in enumerate(qo):
        j = no[min(r, len(no) - 1)]
        if nb["mask"][j]:
            n[k], el[k], z[k] = nb["n"][j], nb["el"][j].clamp(min=0), nb["z"][j]
    return n, el, z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphs", default="out/graphs/graphs.pt")
    p.add_argument("--no-formula", action="store_true")
    args = p.parse_args()
    data, split = load_graphs(args.graphs, args.no_formula)
    train = split["train"]
    Xtr = np.stack([descriptor(s, use_formula=not args.no_formula) for s in train])
    Ktr = np.array([len(s["x"]) for s in train])

    for name in ("val", "test"):
        qs, parts = split[name], []
        for i in range(0, len(qs), 64):
            chunk = qs[i : i + 64]
            preds = []
            for q in chunk:
                d = descriptor(q, use_formula=not args.no_formula)
                cand = np.flatnonzero(Ktr == len(q["x"]))
                if not len(cand):
                    cand = np.arange(len(train))
                j = cand[((Xtr[cand] - d) ** 2).sum(1).argmin()]
                preds.append(copy_prediction(q, train[j]))
            b = collate(chunk)
            parts.append(score_graphs(*[torch.cat(t) for t in zip(*preds)], b))
        print(f"[{name}] {len(qs)} structures  {fmt(summarise(parts))}")


if __name__ == "__main__":
    main()