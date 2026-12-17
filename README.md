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

New here? Go straight to [Installation](#6-installation) and [Usage](#7-usage).

## Contents

1. [The hackathon problem](#1-the-hackathon-problem)
2. [Our approach](#2-our-approach)
3. [Results](#3-results)
4. [Repository structure](#4-repository-structure)
5. [Script reference](#5-script-reference)
6. [Installation](#6-installation)
7. [Usage](#7-usage)
8. [Data and file formats](#8-data-and-file-formats)
9. [Customising and extending](#9-customising-and-extending)
10. [Known limitations and gotchas](#10-known-limitations-and-gotchas)
11. [Project history](#11-project-history)
12. [References](#12-references)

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

## 5. Script reference

### 5.1 `common.py` — shared building blocks

**Goal.** Keep everything that training and inference must agree on in one place.

- `MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"`.
- `PROMPT_COL` maps a variant name (`base`, `ext`, `shuf`) to the dataset column that holds its prompt.
- `load_processor()` returns the Qwen2-VL processor with a fixed pixel budget (`min_pixels = 256·28²`,
  `max_pixels = 400·28²`). A 256 × 256 image is up-sampled to 448 × 448, i.e. ≈ 256 visual tokens. **Training and
  inference must use identical settings.**
- `build_messages(prompt, target=None)` builds the chat turn: image + prompt (+ the assistant answer when training).
- `parse_structure(text)` parses AtomGPT-style text — a line `a b c`, a line `alpha beta gamma`, then `El x y z`
  lines — into lengths, angles, elements and fractional coordinates (`None` if it cannot). Surrounding text is ignored.
- `parse_miller(text)` extracts a Miller-index triple if the text mentions one.

### 5.2 `features.py` — classical STEM image analysis

**Goal.** Turn an image into a few trustworthy numbers (lattice lengths and angle, optionally column statistics) that
a language model can read. No training and no labels are involved.

**How it works**

1. The image is converted to grayscale and normalised to [0, 1].
2. `autocorr_lattice` computes an *overlap-normalised autocorrelation* with FFTs: for every shift, the Pearson
   correlation between the image and its shifted copy, computed only over the overlapping region (shifts that
   overlap less than 30 % of the image are ignored). A periodic crystal produces a lattice of peaks at its
   translation vectors.
3. Local maxima ≥ 0.70 (excluding an 8-px disc around zero shift) are candidates. Only peaks within `REL_THR`
   (default 0.99) of the highest peak are kept; they are refined to sub-pixel accuracy with a parabolic fit.
4. The shortest vector is `u`; `v` is the shortest vector that is not collinear with `u`. A Lagrange–Gauss reduction
   gives a canonical basis (|u| ≤ |v|, γ ≥ 90°). If no second vector exists only `u` is returned; if no peak
   qualifies, nothing is.
5. `stem_features` also finds atomic columns as intensity maxima of the Gaussian-smoothed image (σ = 1.5 px) and
   computes the median nearest-neighbour distance (`nn_px`). If a cell was found, the maxima are folded into the unit
   cell to count distinct columns and their relative brightness (`sites`); otherwise their brightness values are
   clustered (`classes`).
6. `feature_text(f, scale)` writes the hint, converting pixels to Å with the calibrated scale (without a scale it
   writes pixels). Three templates exist (numbers illustrative; the unit is written as `A`):

```text
Approximate measurements from image analysis: lattice a=3.19A b=3.19A gamma=120.
Approximate measurements from image analysis: shortest lattice period=3.19A, second period not resolved.
Approximate measurements from image analysis: no lattice period resolved within the image.
```

**Settings** (environment variables, read when the module is imported):

| Variable | Default | Meaning |
|---|---|---|
| `REL_THR` | `0.99` | autocorrelation peaks must reach this fraction of the highest peak |
| `PEAK_THR` | `0.04` | relative intensity threshold for atomic-column detection |
| `USE_COLUMNS` | `0` | `1` adds column count, relative brightness and nearest-column distance to the hint |

`MIN_OVERLAP` and `ABS_THR` are constants at the top of the file. The hint text is baked into the prepared dataset,
so changing a setting means re-running `prepare_data.py` and retraining.

### 5.3 `prepare_data.py` — build the dataset

**Goal.** Produce `data_final/`, the single dataset all other scripts read: image, ground truth, extracted features
and the three prompt variants.

**How it works**

1. Loads the Hugging Face dataset and uses its own `train` / `test` split. If there is no `test` split, it holds out
   `--test_size` (default 10 %) using `--split_seed`.
2. Normalises the rows into `id` (prefixed `train-` / `test-`), RGB `image`, `prompt_base` (the dataset's question)
   and `target` (the ground-truth structure text).
3. Runs `features.stem_features` on every image (`--num_proc` workers) and stores the result as JSON in `feat`.
4. **Calibrates Å per pixel on the train labels only.** For every train image with a detected lattice it computes
   (true shortest in-plane lattice length) / (detected `a_px`), finds the mode of the log-ratio histogram and takes
   the median of all ratios within 5 % of that mode (the diagnostics scripts hard-code the result, 0.05 Å/px).
   It prints diagnostics — share of images with a lattice, share within 5 % of the mode, the error of the *classical*
   lattice finder alone, a breakdown by lattice length — and falls back to pixel units (with a warning) if fewer than
   half of the images agree on one scale. `--scale` overrides the calibration.
5. Builds `prompt_ext` (`prompt_base` + newline + hint) and `prompt_shuf` (the same, but with the hint of another,
   randomly permuted image of the same split; permutation seed 0).
6. Saves everything with `save_to_disk` and prints one example of each prompt.

No test label is used anywhere in this script.

```bash
uv run python prepare_data.py --out data_final
uv run python prepare_data.py --out data_dbg --limit 64 --num_proc 2   # quick debug run
USE_COLUMNS=1 uv run python prepare_data.py --out data_cols            # hints with column statistics
```

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | `knc6/microscopygpt-c2db-stem` | Hugging Face dataset id |
| `--out` | `data_prepared` | output directory (**use `data_final`**, see section 10) |
| `--test_size`, `--split_seed` | `0.1`, `42` | only used if the dataset has no `test` split |
| `--scale` | `0` | force Å/px (`0` = calibrate) |
| `--limit` | `0` | debug: use only the first N rows per split |
| `--num_proc` | `4` | workers for feature extraction |

### 5.4 `train.py` — LoRA fine-tuning

**Goal.** Fine-tune Qwen2-VL-2B-Instruct to turn (image, prompt) into structure text, for one prompt variant.

**How it works**

- Loads the model in bf16 on GPU 0 and adds LoRA adapters (r = 16, α = 32, dropout 0.05) to `q/k/v/o_proj` and
  `gate/up/down_proj` (these names exist in the language model; the vision encoder is not adapted).
- The collator renders the chat (image + prompt → answer) and masks every token up to the assistant marker, so the loss
  covers the answer text only.
- A **pre-flight** forward/backward pass on the longest targets prints the token count, loss and peak GPU memory, so an
  out-of-memory error appears in seconds rather than after an hour.
- Training uses the Hugging Face `Trainer`: cosine learning-rate schedule, 3 % warm-up, bf16. With the defaults
  (3 epochs, batch 2 × accumulation 8 = 16) that is ≈ 600 optimiser steps. There is no validation loop and no
  intermediate checkpoint; the final adapter is saved to `--out`.

```bash
uv run python train.py --data data_final --variant ext --seed 0 --out runs/ext_s0
uv run python train.py --data data_final --variant ext --out runs/_dbg --max_steps 5        # smoke test
uv run python train.py --data data_final --variant ext --out runs/ext_s0 --bs 1 --accum 16 # less GPU memory
```

| Option | Default | Meaning |
|---|---|---|
| `--variant` | required | `base`, `ext` or `shuf` (which prompt column is used) |
| `--out` | required | adapter output directory, e.g. `runs/ext_s0` |
| `--data` | `data_final` | prepared dataset |
| `--seed` | `0` | random seed |
| `--epochs`, `--lr` | `3`, `1e-4` | schedule |
| `--bs`, `--accum` | `2`, `8` | per-step batch and gradient accumulation (effective batch = product) |
| `--max_steps` | `-1` | cap on optimiser steps (smoke tests) |

### 5.5 `predict.py` — generate structures for the test split

**Goal.** Produce one predicted structure text per test image with a trained adapter.

**How it works.** Loads the base model plus the LoRA adapter, builds the prompt from the chosen column, runs
left-padded batches with greedy decoding (`do_sample=False`, `max_new_tokens=640`) and writes one JSON line per image
with `id`, `target` and `prediction`. The ground truth is copied into the output so `evaluate.py` needs nothing else.
**`--variant` must be the one the adapter was trained with.** The output directory must exist (`mkdir -p preds`).

```bash
uv run python predict.py --data data_final --variant ext --adapter runs/ext_s0 --out preds/ext_s0.jsonl
uv run python predict.py --data data_final --variant ext --adapter runs/ext_s0 --out /tmp/t.jsonl \
    --limit 16 --max_new_tokens 128                                                      # quick check
```

Other options: `--bs` (default 8), `--data` (default `data_prepared`, so pass `--data data_final`).

### 5.6 `evaluate.py` — metrics and paired statistics

**Goal.** Score predictions and test whether one variant is better than another on the same images.

**How it works.** Each target and prediction is parsed with `common.parse_structure` and turned into a pymatgen
`Structure`. Per image it records:

| Metric | Meaning |
|---|---|
| `valid_%` | the prediction text parses into a `Structure` |
| `match_%` | `StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10)` finds the prediction equivalent to the target |
| `rmsd_matched` | mean RMS displacement returned by the matcher, over matched structures only (pymatgen-normalised, see section 10) |
| `formula_%`, `natoms_%` | same reduced formula / same number of atoms (among valid predictions) |
| `miller_%` | Miller indices reproduced (only if the target text contains them) |
| `MAE_a … MAE_gamma` | mean absolute error of the six lattice parameters, in Å and degrees (among valid predictions) |

For `--ext` versus `--base` it then prints, per seed: the mean paired difference of each error (negative = `--ext`
better), a 95 % bootstrap confidence interval (5,000 resamples) and a Wilcoxon signed-rank p-value, plus a McNemar exact
test on the match flag. Finally it prints a summary table over all files.

```bash
uv run python evaluate.py --base preds/base_s0.jsonl preds/base_s1.jsonl \
                          --ext  preds/ext_s0.jsonl  preds/ext_s1.jsonl     # same order = same seeds
uv run python evaluate.py --base preds/ext_s0.jsonl --ext preds/ext_s0.jsonl   # one file: read the summary table
```

`evaluate.py` is model-agnostic: any JSONL with `id`, `target`, `prediction` (structure text) can be scored.

### 5.7 `paper_metrics.py` — distribution-level comparison with the paper

**Goal.** Compare the *distributions* of predicted and true properties, as MicroscopyGPT's Table 1 does for C2DB.

**How it works.** Reads every `preds/<variant>_s<seed>.jsonl` (the `_s<seed>` part of the name is required), computes
*a*, *b*, *γ*, space-group number (`SpacegroupAnalyzer`, `symprec=0.1`) and molecular weight for target and
prediction, and reports KL divergence (50-bin histograms) and earth-mover's distance (on raw values and on histogram
heights) averaged over seeds, followed by the paper's C2DB numbers that are embedded in the script.

```bash
uv run python paper_metrics.py
```

### 5.8 `check_columns.py` — diagnostic: atomic-column counting

**Goal.** Check whether the number of distinct atomic columns per unit cell found by `features.py` (`sites`, used in
the hint only with `USE_COLUMNS=1`) agrees with the truth.

**How it works.** For each train image whose detected cell area is within 10 % of the labelled one, it counts the true
columns — atoms whose in-plane positions coincide within 0.4 Å are one column — and prints the share of images where the
detected count is exact, too high or too low.

```bash
uv run python check_columns.py data_final
```

### 5.9 `show_lattice_example.py` — diagnostic figure

**Goal.** Make the lattice finder inspectable.

**How it works.** Picks up to three examples automatically (a hexagonal cell and a rectangular cell where the hint
matches the label, and one where it does not) or the indices given with `--idx`. Each row shows: (1) the image with
detected intensity maxima, (2) the autocorrelation map with accepted/rejected peaks and the chosen vectors `u`, `v`,
(3) the image with the detected cell and lattice points, with detected vs. labelled *a*, *b*, *γ* in the title.

```bash
uv run python show_lattice_example.py data_final                       # writes lattice_examples.png
uv run python show_lattice_example.py data_final --split train --idx 0 5 9 --out my_examples.png
```

### 5.10 `overnight.sh` — full experiment

**Goal.** Run the whole comparison unattended and reproducibly.

**How it works**

1. **Smoke test** (aborts on any failure): 5 training steps, 16-sample prediction and an evaluation for `base` and
   `ext`, so a broken environment fails in minutes.
2. **Main loop** for seeds 0, 1, 2: train + predict `base`, train + predict `ext`, evaluate (`results_ext_vs_base.txt`),
   train + predict `shuf`, evaluate (`results_ext_vs_shuf.txt`). Finished steps are skipped, so re-running resumes.
3. Logs go to `logs/`; adapters to `runs/`; predictions to `preds/`.

| Environment variable | Default | Meaning |
|---|---|---|
| `DATA` | `data_final` | prepared dataset directory |
| `TRAIN_ARGS` | empty | extra arguments for `train.py`, e.g. `"--bs 1 --accum 16"` on a smaller GPU |
| `SMOKE_ONLY` | `0` | `1` = run only the smoke test |

---

## 6. Installation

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

## 7. Usage

### 7.1 Step by step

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

### 7.2 Reproduce everything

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

### 7.3 Predict a single new image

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

### 7.4 Re-using individual pieces

- **Lattice finder for any periodic atomic-resolution image:** `from features import stem_features;
  stem_features(pil_image)` returns a dict in pixels (`a_px`, `b_px`, `gamma`, …; keys are absent when not found).
- **Scoring another model:** write a JSONL with `id`, `target`, `prediction` (structure text) and pass it to
  `evaluate.py`, e.g. `--base other_model.jsonl --ext ours.jsonl`.

---

## 8. Data and file formats

**Source dataset** (`knc6/microscopygpt-c2db-stem`) — columns used: `id`, `image` (256 × 256), `question`, `answer`.
According to the MicroscopyGPT paper the images are simulated with AtomVision from C2DB structures.

**Prepared dataset** (`data_final/`, a `DatasetDict` with `train` and `test`):

| Column | Content |
|---|---|
| `id` | `train-<original id>` or `test-<original id>` |
| `image` | the STEM image (RGB) |
| `prompt_base` | the dataset's question |
| `target` | ground-truth structure text (the dataset's answer) |
| `feat` | JSON string from `features.stem_features`: `a_px`, `b_px`, `gamma`, `nn_px`, and `sites` or `classes` |
| `prompt_ext` | `prompt_base` + newline + hint line |
| `prompt_shuf` | `prompt_base` + newline + hint line of another random image |

**Structure text** (what the model writes and `parse_structure` reads; leading/trailing prose is tolerated):

```text
<a> <b> <c>
<alpha> <beta> <gamma>
<El> <x> <y> <z>
<El> <x> <y> <z>
...
```

**Other artefacts**

| Path | Created by | Content |
|---|---|---|
| `runs/<variant>_s<seed>/` | `train.py` | LoRA adapter (`adapter_config.json` + weights) |
| `preds/<variant>_s<seed>.jsonl` | `predict.py` | one JSON object per test image: `id`, `target`, `prediction` |
| `results_<tested>_vs_<reference>.txt` | `overnight.sh` | paired statistics + summary table from `evaluate.py` |
| `logs/` | `overnight.sh` | train / predict / evaluate logs |
| `lattice_examples.png` | `show_lattice_example.py` | diagnostic figure |

---

## 9. Customising and extending

- **Add a prompt variant.** Add a column in `add_prompts()` (`prepare_data.py`) and register it in `PROMPT_COL`
  (`common.py`); `--variant` in `train.py` / `predict.py` picks it up. The loops in `overnight.sh` use fixed names and
  need a manual edit.
- **Change the hint.** Edit `feature_text()`, or set `USE_COLUMNS=1` for column statistics (check with
  `check_columns.py` first that the column counting is reliable). Regenerate the dataset and retrain.
- **Tune the lattice finder.** Adjust `REL_THR` / `PEAK_THR`, look at `show_lattice_example.py`, then re-run
  `prepare_data.py`.
- **Another backbone.** Change `MODEL_ID` and update (a) the model class in `train.py` / `predict.py`, (b) the LoRA
  `target_modules` in `train.py`, (c) the assistant marker `<|im_start|>assistant` in `Collator` (Qwen/ChatML-specific),
  (d) the pixel settings in `load_processor()`.
- **Another dataset.** It needs columns `id`, `image`, `question`, `answer`, with answers in the structure-text format
  above. A different pixel size is handled by the calibration (or `--scale`); update `SCALE` in the two diagnostics.
- **Hyper-parameters.** Training options are CLI arguments of `train.py`; the LoRA configuration is in the file.

---

## 10. Known limitations and gotchas

- **Default data directories disagree.** `prepare_data.py --out` and `predict.py --data` default to `data_prepared`;
  `train.py` and `overnight.sh` default to `data_final`. Always pass the path explicitly (the commands above do).
- **Run from the repository root.** There is no installable package; scripts import each other directly.
- **Pixel scale in the diagnostics.** `check_columns.py` and `show_lattice_example.py` hard-code `SCALE = 0.05` Å/px.
  `prepare_data.py` calibrates its own value; update the constants if you use different images.
- **RMSD definition.** `evaluate.py` reports the RMS displacement from pymatgen's `StructureMatcher.get_rms_dist`,
  which is *normalised* by (V/N)^(1/3) (cell volume per atom), i.e. dimensionless, and it is averaged over matched
  structures only (≈ 85 % of the test set for `ext`). The cell volume of a 2D material includes the vacuum layer, so
  the normalised value understates the displacement in Å; multiply by (V/N)^(1/3) of the structure to convert.
  Likewise `stol` is a fraction of that length, so `match` is more permissive than it may look. Check which definition
  the "< 0.1 Å" target refers to before quoting the number.
- **The hint covers the in-plane lattice only.** *c* and the z coordinates are predicted from learned priors. The hint
  lists the shorter vector first and uses γ ≥ 90°, while labels may use another axis order or the supplementary angle;
  the model has to learn this mapping. When no (or only one) lattice vector is found the hint says so.
- **Processor settings are part of the model contract.** `load_processor()` passes `min_pixels` / `max_pixels` to
  `AutoProcessor.from_pretrained`. After upgrading `transformers`, check that a batch still contains ≈ 256
  `<|image_pad|>` tokens per image.
- **`torch_dtype` deprecation.** On transformers ≥ 5, `from_pretrained(torch_dtype=…)` (used in `train.py`,
  `predict.py`) is deprecated in favour of `dtype=…`; it still works but warns.
- **One greedy sample per image.** No candidate sampling, re-ranking or physics-based verification.
- **No validation split.** `train.py` runs a fixed schedule and saves the final adapter.
- **Environment.** Only lower bounds are pinned; the exact versions behind the reported numbers are not recorded.
  Commit `uv.lock` from now on.
- **Out of memory.** Lower `--bs` and raise `--accum` so that `bs × accum` stays 16
  (`TRAIN_ARGS="--bs 1 --accum 16"` for `overnight.sh`).

**Open items**

- [ ] Export predictions to the leaderboard format (`csv.zip` + `metadata.json` + `run.sh`). Check the exact schema on
      the AtomGen page first; the AtomBench tooling of the same group uses CSVs with `id`, `target` and `prediction`
      columns holding POSCAR strings. Note that `id` carries a `test-` prefix here.
- [ ] Dockerfile and/or conda `env.yml` (the challenge asks for one).
- [ ] Forward STEM simulation to verify or re-rank predicted structures.
- [ ] Unify the default data directory across scripts.
- [ ] Add a `LICENSE` file — none is included yet, so reuse rights are undefined.

---

## 11. Project history

The final approach replaced earlier explorations that were removed from the working tree in commit `e747f97`
("Restructured everything for final approach") but remain in the git history (`git checkout e747f97^`). From the
commit messages:

1. Peak analysis of STEM columns, without a neural network.
2. Column-graph models: periodic graphs built from fitted STEM columns, a regression GNN with a flip-invariant loss, a
   flow-matching model for per-column atom count / elements / z, a nearest-neighbour baseline, atomic-number element
   features, rotation augmentation and a held-out-element split.
3. Relaxing and ranking flow-matching candidates with MACE / CHGNet, and a tilted-view feasibility test for z.
4. The VLM fine-tuning with lattice hints described in this README.

---

## 12. References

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