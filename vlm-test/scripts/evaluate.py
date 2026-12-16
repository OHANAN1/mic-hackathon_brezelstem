import numpy as np
import torch
from common import MODEL_ID, make_messages, parse_answer
from datasets import load_dataset
from peft import PeftModel
from pymatgen.analysis.structure_matcher import StructureMatcher
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

CKPT = "checkpoints/qwen2vl-stem/final"
processor = AutoProcessor.from_pretrained(CKPT)
processor.tokenizer.padding_side = "left"  # left-pad for generation

base = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base, CKPT).eval()


@torch.no_grad()
def predict(images, questions, max_new_tokens=512):
    texts = [
        processor.apply_chat_template(
            make_messages(q), tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
    inputs = processor(
        text=texts,
        images=[im.convert("RGB") for im in images],
        return_tensors="pt",
        padding=True,
    ).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(
        out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )


test = load_dataset("knc6/microscopygpt-c2db-stem")["test"]

import os

if os.environ.get("DEBUG") == "1":
    test = test.select(range(16))

sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)

n_valid = n_match = n_miller = n_comp = 0
rms, lat_mae = [], []
BS = 8
for i in range(0, len(test), BS):
    batch = test[i : i + BS]
    preds = predict(batch["image"], batch["question"])
    for pred, gt in zip(preds, batch["answer"]):
        true_s, true_m = parse_answer(gt)
        try:
            pred_s, pred_m = parse_answer(pred)
        except Exception:
            continue
        n_valid += 1
        n_miller += pred_m == true_m
        n_comp += (
            pred_s.composition.reduced_formula == true_s.composition.reduced_formula
        )
        lat_mae.append(
            np.abs(
                np.array(pred_s.lattice.abc[:2]) - np.array(true_s.lattice.abc[:2])
            ).mean()
        )
        r = sm.get_rms_dist(pred_s, true_s)
        if r is not None:
            n_match += 1
            rms.append(r[0])

N = len(test)
print(f"valid outputs      : {n_valid/N:.1%}")
print(f"correct composition: {n_comp/N:.1%}")
print(f"Miller index acc.  : {n_miller/N:.1%}")
print(f"structure match    : {n_match/N:.1%}")
print(f"in-plane a,b MAE   : {np.mean(lat_mae):.3f} Å")
print(f"mean RMS (matched) : {np.mean(rms):.3f}")

# Single example -> CIF
print(preds[0])
parse_answer(preds[0])[0].to(filename="predicted.cif")
