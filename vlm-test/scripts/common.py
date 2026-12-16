import re
import numpy as np
from pymatgen.core import Structure, Lattice

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

MILLER_RE = re.compile(r"miller index is\s*\(\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*\)", re.I)
SPLIT_RE = re.compile(r"\.?\s*The miller index", re.I)


def parse_answer(text: str):
    """
    Parse
        3.25 3.25 18.23
        90 90 120
        Mo 0.000 0.000 0.505
        ...
        Se 0.667 0.333 0.411. The miller index is (0 0 1).
    -> (pymatgen Structure, miller tuple or None)
    """
    m = MILLER_RE.search(text)
    miller = tuple(int(g) for g in m.groups()) if m else None

    struct_part = SPLIT_RE.split(text)[0]
    lines = [l.split() for l in struct_part.strip().splitlines() if l.strip()]

    a, b, c = map(float, lines[0][:3])
    alpha, beta, gamma = map(float, lines[1][:3])

    species, coords = [], []
    for l in lines[2:]:
        if len(l) < 4:
            continue
        species.append(l[0])
        coords.append([float(x.rstrip(".")) for x in l[1:4]])

    lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    return Structure(lattice, species, coords), miller


def make_messages(question: str, answer: str | None = None):
    msgs = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    if answer is not None:
        msgs.append(
            {"role": "assistant", "content": [{"type": "text", "text": answer.strip()}]}
        )
    return msgs


def base_id(sample_id: str) -> str:
    # 'MoSSe-de7ac5fc6945_1x1x1_001' -> 'MoSSe-de7ac5fc6945'
    return sample_id.split("_")[0]
