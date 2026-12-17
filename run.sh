#!/usr/bin/env bash
set -euo pipefail
uv sync --frozen
uv run python prepare_data.py        # add the arguments you used to build data_final
bash overnight.sh
uv run python make_submission.py --pred preds/ext_s0.jsonl --name benchmark
