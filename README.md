<p align="center">
  <img src="brezelstem-logo.svg" width="280" alt="BrezelSTEM logo">
</p>

# mic-hackathon_brezelstem

**Atomic structure from STEM images** — team *brezelstem*'s entry to challenge 2.8 of the *ML for Microscopy*
hackathon (challenge proposed by Kamal Choudhary, Johns Hopkins University).

Given a simulated 256 × 256 STEM image of a 2D material from the C2DB database (plus its chemical formula), the code
predicts the **complete crystal structure as text**: the three lattice lengths, the three lattice angles and, for
every atom, its element and fractional coordinates.

The final approach combines two ingredients:

1. **Classical image analysis** ([`features.py`](features.py)) measures the in-plane lattice (*a*, *b*, *γ*) directly
   from the image with a normalised autocorrelation. No learning is involved.
2. **A LoRA-fine-tuned vision-language model** (Qwen2-VL-2B-Instruct) writes the structure. The measured lattice is
   handed to it as one extra line of plain text in the prompt (a "hint").

On the official 352-image test split (3 training seeds) the hint raises the structure-match rate from ≈ 70 % to
≈ 85 % and cuts the mean absolute error (MAE) of *a* and *b* by a factor of ≈ 2.6–3 and of *γ* by a factor of ≈ 7,
compared with the same VLM fine-tuned without the hint (see [Results](#3-results)).

New here? Go straight to [Installation](#5-installation) and [Usage](#6-usage).

Interesting links:
- [Explaination video for submission.](https://youtu.be/_lCrMmB88tM)
- [Project summary for submission.](https://nx43485.your-storageshare.de/s/yrGPtdk6obp8Ee3)

## Contents

1. [The hackathon problem](#1-the-hackathon-problem)
2. [Our approach](#2-our-approach)
3. [Results](#3-results)
4. [Repository structure](#4-repository-structure)
5. [Installation](#5-installation)
6. [Usage](#6-usage)
7. [References](#7-references)
8. [License](#8-license)

---

## 1. The hackathon problem

**Challenge 2.8 — Atomic structure from STEM images.** Participants predict the full 2D crystal structure
(lattice parameters, atom types and fractional coordinates) directly from *simulated* STEM images of 2D materials
from the C2DB database, in the spirit of the MicroscopyGPT vision-language-model paper. Any AI or physics-based
model may be used (GPT, VAE, diffusion, …).

| | |
|---|---|
| **Input** | 3,507 simulated STEM images (256 × 256 px), each paired with its atomic structure in text form. Official split: **3,155 train / 352 test**. Participants must train on the train split only. |
| **Dataset** | [`knc6/microscopygpt-c2db-stem`](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem) (Hugging Face Hub) |
| **Expected output** | A predicted structure for every test image, as `csv.zip` in the format of the [JARVIS-Leaderboard](https://atomgptlab.github.io/jarvis_leaderboard/AI/AtomGen/) (AtomGen sub-category), together with the full code, a reproducible environment (Dockerfile or conda `env.yml`) and a reproducible run script. |
| **Minimum targets** | MAE of lattice parameter *a* **< 0.3 Å**; RMSD between predicted and true structures **< 0.1 Å**. |
| **Encouraged** | Physics-based checks, e.g. forward STEM simulation to verify predictions. |

---

## 2. Our approach

### 2.1 Idea

A vision-language model (VLM) is good at *writing* a structure file — format, composition, plausible atom positions —
but has to estimate lattice lengths from a resized picture. Measuring the periodicity of an image is, on the other
hand, a classical signal-processing problem. We split the work accordingly:

| Sub-task | Done by |
|---|---|
| Measure the in-plane lattice (a, b, γ) in pixels and convert it to Å | `features.py` (autocorrelation) + one global Å/px factor calibrated on the training labels |
| Write the full structure text: lengths, angles, elements, fractional coordinates | LoRA-fine-tuned Qwen2-VL-2B-Instruct |
| Score the result | `evaluate.py` (pymatgen `StructureMatcher`, lattice errors, paired statistics) |

### 2.2 Pipeline

```text
 STEM image (256×256 px, ≈ 0.05 Å/px)
        │
        ├─► features.py ─► autocorrelation ─► lattice vectors u, v (px)
        │                                          │  × Å/px (calibrated on the train labels)
        │                                          ▼
        │        "Approximate measurements from image analysis: lattice a=… b=… gamma=…"
        │                                          │
        ▼                                          ▼
   Qwen2-VL-2B-Instruct + LoRA  ◄──  prompt = dataset question (contains the formula) + hint line
        │
        ▼
   structure text:  a b c / α β γ / one "El x y z" line per atom
        │
        ▼
   evaluate.py:  parse with pymatgen → StructureMatcher, lattice MAEs, paired statistics
```

### 2.3 The three prompt variants

Every variant uses the same image and the same target; only the prompt differs.

| Variant | Prompt | Purpose |
|---|---|---|
| `base` | The dataset's question (chemical formula + "generate atomic structure description …") | Baseline: a plain fine-tuned VLM |
| `ext` | `base` plus one line such as `Approximate measurements from image analysis: lattice a=3.19A b=3.19A gamma=120.` (illustrative numbers) | **Our method** |
| `shuf` | Same format as `ext`, but the numbers belong to a *different, randomly chosen* image | Control: shows that the gain comes from the measured values and not merely from a longer prompt |

### 2.4 Relation to MicroscopyGPT

The task follows MicroscopyGPT (Choudhary, 2025), which fine-tunes Llama-3.2-11B-Vision-Instruct with QLoRA to map
STEM images to structure text. We use a roughly five-times smaller model (Qwen2-VL-2B-Instruct, LoRA) and add the
measured lattice as extra input. The structure text format is the one used by the dataset (AtomGPT style).

---

## 3. Results

All numbers are on the official 352-image test split and were produced by [`overnight.sh`](overnight.sh)
(raw output: [`results_ext_vs_base.txt`](results_ext_vs_base.txt), [`results_ext_vs_shuf.txt`](results_ext_vs_shuf.txt)).
`base` and `ext` were trained with seeds 0, 1, 2 (table = mean over seeds); `shuf` was run for seed 2 only.

| Variant | Match rate | MAE a (Å) | MAE b (Å) | MAE c (Å) | MAE γ (°) | RMSD (matched only) | Atom count correct | Formula correct |
|---|---|---|---|---|---|---|---|---|
| `base` | 69.5 % | 0.40 | 0.46 | 0.66 | 7.9 | 0.101 | 83.1 % | 91.7 % |
| `ext` | **85.0 %** | **0.15** | **0.16** | **0.47** | **1.1** | **0.096** | **89.4 %** | **92.4 %** |
| `shuf` (1 seed) | 69.9 % | 0.40 | 0.47 | 0.68 | 7.9 | 0.101 | 83.5 % | 92.0 % |

Per seed the match rate is 69.3–69.9 % for `base` and 83.2–86.6 % for `ext`. Every prediction parsed into a valid
structure, and the α/β errors are exactly 0 for all variants.
**RMSD is pymatgen's length-normalised RMS displacement over matched structures only — see
[section 10](#10-known-limitations-and-gotchas) before comparing it with the "0.1 Å" target.**

### 3.1 What the numbers say

- **The measured hint is what helps.** `ext` beats `base` in every seed, while `shuf` (random hints) performs like
  `base`. In paired tests on the same 352 images, `ext` matches 73 / 81 / 77 structures (seeds 0 / 1 / 2) that `base`
  misses, versus 17 / 20 / 30 the other way round (McNemar exact p < 10⁻⁵ for every seed). The MAE differences for
  *a*, *b*, *c* and *γ* are significant in every seed (Wilcoxon p < 10⁻³).
- **The gain comes from more structures matching, not from tighter atom positions.** The RMSD of structures matched by
  both models is statistically indistinguishable (p = 0.18–0.79).
- **c is the weakest parameter** (MAE ≈ 0.47 Å even with hints). The out-of-plane period and the z coordinates are not
  directly observable in a plan-view projection, so they come from what the model learned about typical structures.

### 3.2 Status against the challenge

| Requirement | Status |
|---|---|
| Predict all 352 test structures | ✅ `predict.py` → `preds/*.jsonl` |
| MAE of *a* < 0.3 Å | ✅ `ext`: 0.14–0.16 Å over three seeds (`base`: 0.38–0.41 Å) |
| RMSD < 0.1 | ✅ `ext`: 0.095–0.097 in pymatgen's normalised units, matched structures only (see section 10) |
| Predictions as leaderboard `csv.zip` | ⬜ not in this repo yet (see open items in section 10) |
| Reproducible environment | ✅ `pyproject.toml` (+ `uv.lock` once committed); ⬜ no Dockerfile / conda `env.yml` yet |
| Reproducible run script | ✅ `overnight.sh` (after `prepare_data.py`) |
| Forward-simulation check of predictions (encouraged) | ⬜ not implemented |

---

## 4. Repository structure

```text
.
├── pyproject.toml             # dependencies (managed with uv)
├── README.md
├── common.py                  # shared constants, processor, chat template, text parsers
├── features.py                # classical STEM image analysis (lattice from autocorrelation)
├── prepare_data.py            # HF dataset → data_final/ (features, calibration, 3 prompt variants)
├── train.py                   # LoRA fine-tuning of Qwen2-VL-2B-Instruct (one variant per run)
├── predict.py                 # test-set generation with a trained adapter → JSONL
├── evaluate.py                # structure metrics + paired statistics between two variants
├── paper_metrics.py           # KLD / EMD distribution metrics, next to the MicroscopyGPT paper's numbers
├── check_columns.py           # diagnostic: detected vs. true number of atomic columns per cell
├── show_lattice_example.py    # diagnostic figure: the lattice finder step by step
├── overnight.sh               # smoke test + 3 variants × 3 seeds + evaluation (resumable)
├── results_ext_vs_base.txt    # output of overnight.sh (paired statistics, seeds 0–2)
└── results_ext_vs_shuf.txt    # output of overnight.sh (paired statistics, seed 2)
```

Created at run time (all git-ignored): `data_final/`, `runs/`, `preds/`, `logs/`.
No trained weights are stored in the repository.

**Data flow**

```text
HF dataset ──prepare_data.py──► data_final/ ──train.py──► runs/<variant>_s<seed>/   (LoRA adapter)
                                    │                              │
                                    └────────── predict.py ◄───────┘
                                                   │
                                                   ▼
                                   preds/<variant>_s<seed>.jsonl ──evaluate.py──────► console, results_*.txt
                                                                 └─paper_metrics.py─► console
```

**Module dependencies:** `common.py` is imported by `prepare_data`, `train`, `predict`, `evaluate`, `paper_metrics`,
`check_columns` and `show_lattice_example`; `features.py` by `prepare_data` and `show_lattice_example`;
`evaluate.py` by `paper_metrics.py` (`to_struct`).

---


## 5. Installation

**Requirements**

- `train.py` and `predict.py` need Linux with an NVIDIA GPU and a recent driver. They place the model on GPU 0 in
  bf16 and have no CPU path; an Ampere-or-newer GPU is recommended. All other scripts run on CPU.
- Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).
- Internet access on first use: the dataset and the Qwen2-VL-2B-Instruct weights come from the Hugging Face Hub
  (several GB).

**Set up**

```bash
git clone https://github.com/OHANAN1/mic-hackathon_brezelstem
cd mic-hackathon_brezelstem
uv sync            # creates .venv and uv.lock from pyproject.toml
```

Run scripts with `uv run python <script>.py …` (or `source .venv/bin/activate`), **always from the repository
root** — the scripts import each other as top-level modules.

- `pyproject.toml` only sets lower bounds. Commit the generated `uv.lock` to freeze exact versions; `uv sync --frozen`
  then reproduces them.
- Another CUDA build of PyTorch: see the commented block in `pyproject.toml` and the
  [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/).
- No uv? `uv export --no-hashes --no-emit-project -o requirements.txt` writes a pip-style requirements file.

---

## 6. Usage

### 6.1 Step by step

```bash
# 0. once
uv sync
mkdir -p runs preds logs

# 1. build the dataset: features, Å/px calibration, three prompt variants (CPU)
uv run python prepare_data.py --out data_final

# 2. (optional) inspect the lattice finder
uv run python show_lattice_example.py data_final
uv run python check_columns.py data_final

# 3. fine-tune one variant (base | ext | shuf) with one seed (GPU)
uv run python train.py --data data_final --variant ext --seed 0 --out runs/ext_s0

# 4. generate structures for the 352 test images (GPU) — same --variant as in training
uv run python predict.py --data data_final --variant ext --adapter runs/ext_s0 --out preds/ext_s0.jsonl

# 5. baseline with the same seed, then a paired comparison
uv run python train.py   --data data_final --variant base --seed 0 --out runs/base_s0
uv run python predict.py --data data_final --variant base --adapter runs/base_s0 --out preds/base_s0.jsonl
uv run python evaluate.py --base preds/base_s0.jsonl --ext preds/ext_s0.jsonl

# 6. distribution-level metrics next to the paper's numbers (reads preds/<variant>_s<seed>.jsonl)
uv run python paper_metrics.py
```

### 6.2 Reproduce everything

```bash
uv run python prepare_data.py --out data_final
SMOKE_ONLY=1 bash overnight.sh                        # optional: 5-step sanity check of the whole chain
nohup bash overnight.sh > overnight.log 2>&1 &        # 3 variants × 3 seeds (resumable)
tail -f overnight.log
# smaller GPU:  TRAIN_ARGS="--bs 1 --accum 16" nohup bash overnight.sh > overnight.log 2>&1 &
```

Results appear in `results_ext_vs_base.txt` and `results_ext_vs_shuf.txt`; run `paper_metrics.py` afterwards.
Training uses `set_seed(--seed)`, but GPU kernels are not forced to be deterministic, so re-runs differ slightly —
which is why three seeds are used.

### 6.3 Predict a single new image

The adapter must come from `train.py`. The image must have the pixel size of the training data (≈ 0.05 Å/px,
256 × 256 px), otherwise the hint is wrong. Save as `infer_one.py` in the repo root:

```python
import torch
from PIL import Image
from peft import PeftModel
from transformers import Qwen2VLForConditionalGeneration

from common import MODEL_ID, build_messages, load_processor, parse_structure
from features import feature_text, stem_features

SCALE = 0.05                                          # Å per pixel of the training images
img = Image.open("my_stem_image.png").convert("RGB")
formula = "MoS2"

# Use the same question template as the dataset: print load_from_disk("data_final")["train"][0]["prompt_base"]
prompt = (f"The chemical formula is {formula}. Generate atomic structure description "
          "with lattice lengths, angles, coordinates, and atom types.")
prompt += "\n" + feature_text(stem_features(img), SCALE)      # omit this line for a `base` adapter

processor = load_processor()
processor.tokenizer.padding_side = "left"
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": 0})
model = PeftModel.from_pretrained(model, "runs/ext_s0").eval()

text = processor.apply_chat_template(build_messages(prompt), tokenize=False, add_generation_prompt=True)
enc = processor(text=[text], images=[img], padding=True, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**enc, max_new_tokens=640, do_sample=False)
answer = processor.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

print(answer)
print(parse_structure(answer))       # dict with lengths / angles / elements / frac, or None if unparsable
```


## 7. References

- Challenge 2.8 "Atomic structure from STEM images", ML for Microscopy hackathon (K. Choudhary, Johns Hopkins University).
- Dataset: <https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem>
- Leaderboard: <https://atomgptlab.github.io/jarvis_leaderboard/AI/AtomGen/> — K. Choudhary *et al.*,
  "JARVIS-Leaderboard: a large scale benchmark of materials design methods", *npj Comput. Mater.* 10 (2024),
  doi:10.1038/s41524-024-01259-w
- K. Choudhary, "MicroscopyGPT: Generating Atomic-Structure Captions from Microscopy Images of 2D Materials with
  Vision-Language Transformers", *J. Phys. Chem. Lett.* 16(27), 7028–7035 (2025), doi:10.1021/acs.jpclett.5c01257
- K. Choudhary, "AtomGPT: Atomistic Generative Pretrained Transformer for Forward and Inverse Materials Design"
  (source of the structure-text format).
- P. Wang *et al.*, "Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution",
  arXiv:2409.12191
- E. J. Hu *et al.*, "LoRA: Low-Rank Adaptation of Large Language Models", arXiv:2106.09685
- C2DB: S. Haastrup *et al.*, *2D Mater.* 5, 042002 (2018); M. N. Gjerding *et al.*, *2D Mater.* 8, 044002 (2021)
- pymatgen `StructureMatcher`: <https://pymatgen.org>

Challenge and dataset: Kamal Choudhary and the ML for Microscopy hackathon organisers.

## 8. License

The code in this repository is released under the [MIT License](LICENSE).

Copyright (c) 2026 Louis Böhm, Marius Walter, Yotam Naftali
