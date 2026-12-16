"""Sample candidates from the flow model, relax each with a pretrained potential
(only z is free, the image fixes x and y) and keep the lowest-energy one.

    python -m scripts.relax_rank --ckpt out/flow/best.pt --calc mace --limit 20

Reports the z error (flip-invariant, matched columns) of: the energy-selected
candidate, the average candidate (= picking at random) and the best candidate
(oracle). If selected ~ average, the energy adds nothing. Also reports
E(selected) - E(true structure): negative means the potential prefers a wrong z.
"""

import argparse
import json
from collections import Counter
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.constraints import FixCartesian
from ase.data import chemical_symbols
from ase.optimize import FIRE

from modules.column_gnn import collate, decode_flow, load_checkpoint, load_graphs, sample_flow
from modules.progress import bar, say, stage


def get_calc(name, device):
    if name == "mace":
        from mace.calculators import mace_mp

        return mace_mp(model="medium", device=device, default_dtype="float32")
    if name == "chgnet":
        from chgnet.model.dynamics import CHGNetCalculator

        return CHGNetCalculator(use_device=device)
    raise ValueError(name)


def candidate_atoms(sample, n, idx, z, vacuum=10.0, fix_xy=True):
    lat = sample["lattice"].numpy().astype(float)
    a, b = np.linalg.norm(lat, axis=1)
    cosg = lat[0] @ lat[1] / (a * b)
    cell2 = np.array([[a, 0.0], [b * cosg, b * np.sqrt(1 - cosg**2)]])
    sym, col, zz = [], [], []
    for k in range(len(n)):
        for s in range(int(n[k])):
            sym.append(chemical_symbols[int(sample["form_Z"][int(idx[k, s])])])
            col.append(k)
            zz.append(float(z[k, s]))
    col, zz = np.array(col), np.array(zz)
    c = zz.max() - zz.min() + 2 * vacuum
    xy = sample["frac"].numpy()[col] @ cell2
    atoms = Atoms(sym, positions=np.c_[xy, zz + c / 2],
                  cell=[[*cell2[0], 0], [*cell2[1], 0], [0, 0, c]], pbc=True)
    if fix_xy:
        atoms.set_constraint(FixCartesian(list(range(len(atoms))), mask=(True, True, False)))
    return atoms, col, sym


def ratio(counts):
    g = reduce(gcd, counts.values())
    return {k: v // g for k, v in counts.items()}


def canon_key(col, sym, z, step):
    k = lambda zv: tuple(sorted((int(c), s, round(float(v) / step)) for c, s, v in zip(col, sym, zv)))
    z = np.asarray(z)
    return min(k(z), k(-z))


def relax(atoms, calc, fmax, steps):
    atoms.calc = calc
    FIRE(atoms, logfile=None).run(fmax=fmax, steps=steps)
    return atoms.get_potential_energy() / len(atoms), atoms.positions[:, 2].copy()


def z_error(sample, col, z_final):
    """Mean |dz| over matched columns with the right atom count, best mirror image."""
    z_final = z_final - z_final.mean()
    mask, n_t = sample["mask"].numpy(), sample["n"].numpy()
    best = None
    for zt in (sample["z"].numpy(), sample["z_f"].numpy()):
        tot, cnt = 0.0, 0
        for k in np.flatnonzero(mask):
            zp = np.sort(z_final[col == k])
            if len(zp) == n_t[k]:
                tot += np.abs(zp - zt[k, : n_t[k]]).sum()
                cnt += n_t[k]
        if cnt and (best is None or tot / cnt < best):
            best = tot / cnt
    return np.nan if best is None else best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphs", default="out/graphs/graphs.pt")
    p.add_argument("--ckpt", default="out/flow/best.pt")
    p.add_argument("--out", default="out/relax")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--calc", default="mace", choices=["mace", "chgnet"])
    p.add_argument("--n-cand", type=int, default=16)
    p.add_argument("--max-relax", type=int, default=8)
    p.add_argument("--steps", type=int, default=50, help="flow sampling steps")
    p.add_argument("--fmax", type=float, default=0.05)
    p.add_argument("--relax-steps", type=int, default=100)
    p.add_argument("--dedupe", type=float, default=0.25, help="Angstrom")
    p.add_argument("--free-xy", action="store_true")
    p.add_argument("--no-formula-filter", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    model, kind = load_checkpoint(args.ckpt, args.device)
    assert kind == "flow", "relax_rank needs the flow checkpoint"
    stage(1, 4, "loading graphs")
    _, split = load_graphs(args.graphs)
    stage(2, 4, f"loading {args.calc} potential")
    calc = get_calc(args.calc, args.device)
    samples = split[args.split][: args.limit]
    stage(3, 4, f"sampling, relaxing and ranking candidates for {len(samples)} structures")
    rows = []
    for si, s in enumerate(bar(samples, "structures")):
        K = len(s["x"])
        b = collate([s] * args.n_cand, args.device)
        n, cls, z = decode_flow(model, sample_flow(model, b, args.steps, seed=si), b)
        n, cls, z = (t.view(args.n_cand, K, *t.shape[1:]).cpu().numpy() for t in (n, cls, z))
        counts = json.loads(s["formula"])
        seen, cands = set(), []
        for c in range(args.n_cand):
            atoms, col, sym = candidate_atoms(s, n[c], cls[c], z[c], fix_xy=not args.free_xy)
            if counts and not args.no_formula_filter and ratio(Counter(sym)) != ratio(counts):
                continue
            key = canon_key(col, sym, atoms.positions[:, 2], args.dedupe)
            if key not in seen:
                seen.add(key)
                cands.append((atoms, col))
        row = dict(id=s["id"], n_generated=args.n_cand, n_unique_valid=len(cands))
        if not cands:
            rows.append({**row, "status": "no_candidate_matches_formula"})
            continue
        res = []
        for atoms, col in bar(cands[: args.max_relax], "relaxing", tty_only=True, leave=False):
            e, zf = relax(atoms, calc, args.fmax, args.relax_steps)
            res.append((e, z_error(s, col, zf)))
        e = np.array([r[0] for r in res])
        err = np.array([r[1] for r in res])
        row.update(status="ok", n_relaxed=len(res), err_selected=err[e.argmin()],
                   err_mean=np.nanmean(err), err_oracle=np.nanmin(err) if np.isfinite(err).any() else np.nan)
        if s["mask"].all():  # complete truth available: energy of the true structure
            t_atoms, t_col, _ = candidate_atoms(s, s["n"].numpy(), s["el"].numpy().clip(0),
                                                s["z"].numpy(), fix_xy=not args.free_xy)
            row["dE_selected_minus_truth_eV_atom"] = e.min() - relax(t_atoms, calc, args.fmax, args.relax_steps)[0]
        rows.append(row)
        say({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    stage(4, 4, "summary")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    ok = df[df["status"] == "ok"]
    print(f"\n{len(ok)}/{len(df)} structures with candidates")
    if len(ok):
        print(ok[["err_selected", "err_mean", "err_oracle"]].mean().round(3).to_string())
        if "dE_selected_minus_truth_eV_atom" in ok:
            print("dE selected - truth (eV/atom):",
                  ok["dE_selected_minus_truth_eV_atom"].describe().round(4).to_dict())


if __name__ == "__main__":
    main()