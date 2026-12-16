from collections import Counter
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from common import parse_answer, base_id, MODEL_ID

ds = load_dataset("knc6/microscopygpt-c2db-stem")
tok = AutoTokenizer.from_pretrained(MODEL_ID)

# 1) Does every answer parse?
bad = 0
for ex in ds["train"]:
    try:
        parse_answer(ex["answer"])
    except Exception as e:
        bad += 1
        if bad <= 3:
            print("PARSE FAIL:", repr(ex["answer"][:200]), e)
print(f"unparseable answers: {bad}/{len(ds['train'])}")

# 2) Answer length in tokens -> choose max_new_tokens
lens = [len(tok(ex["answer"])["input_ids"]) for ex in ds["train"]]
print(f"answer tokens: mean={np.mean(lens):.0f}, max={max(lens)}")

# 3) Atoms per structure, Miller indices
n_atoms = [len(parse_answer(ex["answer"])[0]) for ex in ds["train"]]
print("atoms/structure: min", min(n_atoms), "max", max(n_atoms))
print(
    "Miller indices:",
    Counter(parse_answer(ex["answer"])[1] for ex in ds["train"]).most_common(10),
)

# 4) Leakage: same material in train and test?
tr = {base_id(i) for i in ds["train"]["id"]}
te = {base_id(i) for i in ds["test"]["id"]}
print(f"materials train={len(tr)}, test={len(te)}, overlap={len(tr & te)}")
print(
    "images per material (train):",
    Counter(Counter(base_id(i) for i in ds["train"]["id"]).values()),
)
