"""Split the train set into the fewest, similarly sized sub-datasets that each use at most n_e elements.

Every structure ends up in exactly one sub-dataset (zero overlap), and every structure of a
sub-dataset only contains elements from that sub-dataset's element group.

Usage:
    python split_train_by_elements.py -n 20            # fewest subsets that work
    python split_train_by_elements.py -n 20 -k 6       # force 6 subsets
"""

import argparse
import csv
import math
import os
import re

import numpy as np
from datasets import load_dataset

BASE_DATASET = "knc6/microscopygpt-c2db-stem"
ELEMENT = re.compile(r"[A-Z][a-z]?")

COVER_ITERS = (
    20000  # annealing steps for finding element groups that cover every structure
)
BALANCE_ITERS = 4000  # annealing steps for evening out the subset sizes
RESTARTS = 3  # attempts at removing one more group before giving up


def element_set(row_id):
    """'Hf4I4S4-8bfb...' -> frozenset({'Hf', 'I', 'S'})"""
    return frozenset(ELEMENT.findall(row_id.split("-")[0]))


class Problem:
    """Choose K element groups (<= n_e elements each) so that every structure fits in one of them.

    Structures with the same element set are kept together ("compositions"), weighted by row count.
    """

    def __init__(self, keys, weights, n_e, rng):
        self.keys = keys
        self.w = np.asarray(weights, dtype=float)
        self.rng = rng
        self.elements = sorted(set().union(*keys))
        self.E = len(self.elements)
        self.n_e = min(n_e, self.E)
        self.index = {e: j for j, e in enumerate(self.elements)}
        self.A = np.zeros((len(keys), self.E), dtype=bool)  # composition x element
        for i, c in enumerate(keys):
            for e in c:
                self.A[i, self.index[e]] = True
        self.Af = self.A.astype(np.float32)

    # ---- initial guess --------------------------------------------------------------------
    def greedy(self, gamma=6.0):
        """Set-cover style start: build one group at a time, always adding the element that brings the most
        still-uncovered compositions close to lying completely inside the group. Always a valid cover.
        """
        A, size = self.Af, self.Af.sum(axis=1)
        unc = np.ones(len(A), dtype=bool)
        groups = []
        while unc.any():
            density = A[unc].sum(
                axis=0
            )  # in how many uncovered sets each element occurs
            g = A[
                np.flatnonzero(unc)[(A[unc] @ density).argmax()]
            ].copy()  # seed: one uncovered set
            while g.sum() < self.n_e:
                base = A @ g
                v = np.where(unc & (base < size), ((base + 1) / size) ** gamma, 0.0)
                score = A.T @ v + 1e-6 * density
                score[g > 0] = -1
                g[score.argmax()] = 1
            unc &= (A @ g) < size
            groups.append(g.astype(bool))
        return np.array(groups)

    def pad(self, G, K):
        """Add groups made of the most common elements until there are K groups."""
        common = np.zeros(self.E, dtype=bool)
        common[np.argsort(-(self.Af.T @ self.w))[: self.n_e]] = True
        return np.vstack([G] + [common] * (K - len(G)))

    # ---- evaluation -----------------------------------------------------------------------
    def eligibility(self, G):
        """missing[i, k] = elements of composition i that group k lacks; elig = fits entirely."""
        missing = self.Af @ (~G).T.astype(np.float32)
        return missing, missing < 0.5

    def assign(self, elig):
        """Give every composition to exactly ONE eligible group (the least loaded one, heaviest first).

        This is the single place that decides overlap: to allow a structure in several subsets
        later, assign it to the m least loaded eligible groups here instead of one.
        """
        K = elig.shape[1]
        n_elig = elig.sum(axis=1)
        owner = np.full(len(self.w), -1)
        one = n_elig == 1
        owner[one] = elig[one].argmax(axis=1)
        loads = np.bincount(owner[one], weights=self.w[one], minlength=K).astype(float)
        multi = np.flatnonzero(n_elig > 1)
        for i in multi[np.argsort(-self.w[multi], kind="stable")]:
            cand = np.flatnonzero(elig[i])
            k = cand[loads[cand].argmin()]
            owner[i] = k
            loads[k] += self.w[i]
        return owner, loads

    # ---- stage 1: make every structure fit somewhere ----------------------------------------
    def cover(self, G):
        missing, elig = self.eligibility(G)
        unc = int((~elig.any(axis=1)).sum())
        best_unc, best_G = unc, G.copy()
        for t in range(COVER_ITERS):
            if unc == 0:
                break
            T = 0.05 ** (t / COVER_ITERS)
            if (
                self.rng.random() < 0.7
            ):  # directed move: pull a missing element into the closest group
                bad = np.flatnonzero(~elig.any(axis=1))
                i = self.rng.choice(bad)
                k = self.rng.choice(np.flatnonzero(missing[i] == missing[i].min()))
                b = self.rng.choice(np.flatnonzero(self.A[i] & ~G[k]))
                a = self.rng.choice(np.flatnonzero(G[k] & ~self.A[i]))
            else:  # random swap
                k = self.rng.integers(len(G))
                a = self.rng.choice(np.flatnonzero(G[k]))
                b = self.rng.choice(np.flatnonzero(~G[k]))
            G[k, a], G[k, b] = False, True
            new_missing, new_elig = self.eligibility(G)
            new_unc = int((~new_elig.any(axis=1)).sum())
            d = new_unc - unc
            if d <= 0 or self.rng.random() < math.exp(-d / T):
                missing, elig, unc = new_missing, new_elig, new_unc
                if unc < best_unc:
                    best_unc, best_G = unc, G.copy()
            else:
                G[k, a], G[k, b] = True, False
        return best_G, best_unc

    # ---- stage 2: even out the sizes, never uncovering anything -----------------------------
    def balance(self, G):
        _, elig = self.eligibility(G)
        owner, loads = self.assign(elig)
        spread = loads.max() - loads.min()
        best = (spread, G.copy(), owner)
        mean_load = self.w.sum() / len(G)
        for t in range(BALANCE_ITERS):
            T = 0.1 * mean_load * 0.01 ** (t / BALANCE_ITERS)
            k = self.rng.integers(len(G))
            needed = self.A[owner == k].any(axis=0)
            free = np.flatnonzero(
                G[k] & ~needed
            )  # dropping these can't uncover anything
            spare = np.flatnonzero(~G[k])
            if len(free) == 0 or len(spare) == 0:
                continue
            a, b = self.rng.choice(free), self.rng.choice(spare)
            G[k, a], G[k, b] = False, True
            new_owner, new_loads = self.assign(self.eligibility(G)[1])
            new_spread = new_loads.max() - new_loads.min()
            d = new_spread - spread
            if d <= 0 or self.rng.random() < math.exp(-d / T):
                owner, spread = new_owner, new_spread
                if spread < best[0]:
                    best = (spread, G.copy(), owner)
            else:
                G[k, a], G[k, b] = True, False
        return best[1], best[2]

    # ---- search over the number of subsets --------------------------------------------------
    def drop_group(self, G, attempt):
        """Remove one group: the one that is least needed (attempt 0), the next one (1), or a random one."""
        elig = self.eligibility(G)[1]
        only = elig.sum(axis=1) == 1  # compositions with a single home
        needed = np.array([(only & elig[:, k]).sum() for k in range(len(G))])
        order = np.argsort(needed, kind="stable")
        k = order[attempt] if attempt < 2 else self.rng.integers(len(G))
        return np.delete(G, k, axis=0)

    def solve(self, K=None):
        """Start from a valid greedy cover, then remove groups one by one, repairing coverage each time."""
        K_lo = math.ceil(
            self.E / self.n_e
        )  # the groups must jointly contain every element
        if K is not None and K < K_lo:
            raise ValueError(
                f"K={K} is too small: {self.E} elements need at least {K_lo} groups of {self.n_e}."
            )
        G = self.greedy()
        target = max(K or 1, K_lo)
        print(f"greedy start: {len(G)} subsets")
        while len(G) > target:
            for attempt in range(RESTARTS):
                trial, unc = self.cover(self.drop_group(G, attempt))
                if unc == 0:
                    G = trial
                    print(f"valid split with {len(G)} subsets")
                    break
            else:
                break  # could not remove another group
        if K is not None and len(G) > K:
            raise ValueError(
                f"Could not find a valid split with K={K}; the smallest found has {len(G)} subsets."
            )
        if K is not None and len(G) < K:
            G = self.pad(G, K)
        return self.balance(G)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "-n",
        "--n-elements",
        type=int,
        required=True,
        help="max number of elements per subset (n_e)",
    )
    p.add_argument(
        "-k",
        "--k",
        type=int,
        default=None,
        help="number of subsets (default: smallest that works)",
    )
    p.add_argument("--out", default="subsets", help="output directory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--no-save",
        action="store_true",
        help="only print and write summary.csv, skip the parquet files",
    )
    args = p.parse_args()

    ds = load_dataset(BASE_DATASET, split="train")
    ids = list(ds["id"])
    comps = {}
    for idx, rid in enumerate(ids):
        comps.setdefault(element_set(rid), []).append(idx)
    keys = list(comps)

    biggest = max(keys, key=len)
    if len(biggest) > args.n_elements:
        raise SystemExit(
            f"n_e={args.n_elements} is too small: some structures contain {len(biggest)} "
            f"elements ({', '.join(sorted(biggest))})."
        )

    problem = Problem(
        keys,
        [len(comps[k]) for k in keys],
        args.n_elements,
        np.random.default_rng(args.seed),
    )
    try:
        G, owner = problem.solve(args.k)
    except ValueError as err:
        raise SystemExit(str(err))

    rows = [[] for _ in range(len(G))]
    used = [set() for _ in range(len(G))]
    for i, k in enumerate(owner):
        rows[k].extend(comps[keys[i]])
        used[k] |= keys[i]
    assert sorted(r for rs in rows for r in rs) == list(
        range(len(ids))
    ), "every row must be in exactly one subset"
    for k in range(len(G)):
        assert used[k] <= {problem.elements[j] for j in np.flatnonzero(G[k])}

    os.makedirs(args.out, exist_ok=True)
    sizes = [len(r) for r in rows]
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "n_rows", "share", "n_elements", "elements"])
        for k in range(len(G)):
            w.writerow(
                [
                    k,
                    sizes[k],
                    round(sizes[k] / len(ids), 4),
                    len(used[k]),
                    " ".join(sorted(used[k])),
                ]
            )
            print(
                f"subset {k}: {sizes[k]:6d} rows ({sizes[k] / len(ids):5.1%}), {len(used[k])} elements"
            )
            if not args.no_save:
                ds.select(sorted(rows[k])).to_parquet(
                    os.path.join(args.out, f"subset_{k:02d}.parquet")
                )

    spread = (max(sizes) - min(sizes)) / (len(ids) / len(G))
    print(
        f"{len(G)} subsets, size spread (largest - smallest) = {spread:.0%} of the mean size"
    )
    if spread > 0.2:
        print("Sizes are uneven; try a larger -k or n_e.")


if __name__ == "__main__":
    main()
