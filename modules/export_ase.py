#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
import numpy as np
import pandas as pd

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
    scaled = np.array(
        [[float(v) for v in rest[i + 1 : i + 4]] for i in range(0, len(rest), 4)]
    )
    return cellpar, symbols, scaled, miller


def to_atoms(answer: str, pbc) -> tuple[Atoms, str]:
    cellpar, symbols, scaled, miller = parse_answer(answer)
    atoms = Atoms(symbols=symbols, scaled_positions=scaled, cell=cellpar, pbc=pbc)
    return atoms, miller


def extract_ase_atoms(dataset: pd.DataFrame):
    atoms_list = []
    for rec in dataset[["id", "answer"]].to_dict(
        orient="records"
    ):  # skips the image column
        sample_id = str(rec["id"])
        atoms, miller = to_atoms(rec["answer"], True)
        atoms.info.update({"sample_id": sample_id, "miller": miller})
        atoms_list.append(atoms)
    return atoms_list
