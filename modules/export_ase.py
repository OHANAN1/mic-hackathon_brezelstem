#!/usr/bin/env python
"""Save every structure of knc6/microscopygpt-c2db-stem as an ase.Atoms object.

The structure comes from the `answer` column (the supervised label), e.g.
    "3.25 3.25 18.23 90 90 120 Mo 0.000 0.000 0.505 S 0.667 0.333 0.589 ... The miller index is (0 0 1)."
i.e. a b c alpha beta gamma, then repeated `Element fx fy fz` (fractional coordinates).

Outputs (in --out):
  structures.db          ASE database, one row per dataset row, in dataset order.
                         Query keys: sample_id, material_id, split, miller
                         (row id in the db = position + 1; `sample_id` is the HF `id`).
  train.extxyz, test.extxyz   same structures as extended XYZ (one file per HF split),
                         with sample_id / material_id / split / miller in each frame's info.

Atoms are built with the lattice from the label, scaled (fractional) positions,
the atom order of the label, and pbc = (True, True, False) (periodic in-plane,
vacuum along c). Use --pbc-all for fully periodic.

Usage:
    pip install datasets ase
    python export_ase.py --out out/ase
    python export_ase.py --dataset knc6/microscopygpt-c2db-stem --out out/ase --pbc-all

Reading back:
    from ase.db import connect
    db = connect("out/ase/structures.db")
    atoms = db.get(sample_id="MoSSe-de7ac5fc6945_1x1x1_001").toatoms()
    train = [r.toatoms() for r in db.select(split="train")]

    from ase.io import read
    train = read("out/ase/train.extxyz", ":")
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from ase import Atoms
from ase.data import chemical_symbols
from ase.db import connect
from ase.io import write


def parse_answer(text: str) -> tuple[list[float], list[str], list[list[float]], str]:
    """Return (cellpar[6], symbols, scaled_positions, miller) from an `answer` string."""
    m = re.search(r"miller index is\s*\(([^)]*)\)", text)
    miller = m.group(1).strip() if m else ""
    body = text.split("The miller index")[0].replace("\n", " ").strip().rstrip(".")
    tok = body.split()
    cellpar = [float(t) for t in tok[:6]]
    rest = tok[6:]
    if not rest or len(rest) % 4:
        raise ValueError(f"cannot parse atoms from answer: {text[:100]!r}")
    symbols = [rest[i] for i in range(0, len(rest), 4)]
    bad = [s for s in symbols if s not in chemical_symbols]
    if bad:
        raise ValueError(f"unknown element(s) {bad} in answer: {text[:100]!r}")
    scaled = [[float(v) for v in rest[i + 1:i + 4]] for i in range(0, len(rest), 4)]
    return cellpar, symbols, scaled, miller


def to_atoms(answer: str, pbc) -> tuple[Atoms, str]:
    cellpar, symbols, scaled, miller = parse_answer(answer)
    atoms = Atoms(symbols=symbols, scaled_positions=scaled, cell=cellpar, pbc=pbc)
    return atoms, miller


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="knc6/microscopygpt-c2db-stem")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", default=None, help="cache_dir for datasets.load_dataset")
    ap.add_argument("--pbc-all", action="store_true", help="pbc=(True,True,True) instead of (True,True,False)")
    ap.add_argument("--no-extxyz", action="store_true", help="only write the .db")
    a = ap.parse_args(argv)

    from datasets import load_dataset  # imported here so --help works without it

    ds = load_dataset(a.dataset, cache_dir=a.cache_dir)
    print(ds)
    pbc = (True, True, True) if a.pbc_all else (True, True, False)

    a.out.mkdir(parents=True, exist_ok=True)
    db_path = a.out / "structures.db"
    if db_path.exists():
        db_path.unlink()  # rebuild from scratch, never append duplicates
    db = connect(str(db_path))

    per_split: dict[str, list[Atoms]] = {}
    n_fail = 0
    for split, d in ds.items():
        d = d.select_columns(["id", "answer"])  # skip decoding the images
        frames = per_split.setdefault(split, [])
        for rec in d:
            sample_id = str(rec["id"])
            material_id = re.sub(r"_\d+x\d+x\d+_\d+$", "", sample_id)
            try:
                atoms, miller = to_atoms(rec["answer"], pbc)
            except ValueError as e:
                n_fail += 1
                print(f"skip {sample_id}: {e}")
                continue
            info = {"sample_id": sample_id, "material_id": material_id, "split": split, "miller": miller}
            atoms.info.update(info)
            db.write(atoms, key_value_pairs=info)
            frames.append(atoms)

    if not a.no_extxyz:
        for split, frames in per_split.items():
            write(a.out / f"{split}.extxyz", frames, format="extxyz")

    total = sum(len(f) for f in per_split.values())
    print(f"wrote {total} structures to {db_path}"
          + ("" if a.no_extxyz else f" and {', '.join(s + '.extxyz' for s in per_split)}")
          + (f"  ({n_fail} skipped)" if n_fail else ""))
    for split, frames in per_split.items():
        print(f"  {split}: {len(frames)}")


if __name__ == "__main__":
    main()
