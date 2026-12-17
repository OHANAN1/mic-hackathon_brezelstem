#!/usr/bin/env bash
# Smoke test only:  SMOKE_ONLY=1 bash overnight.sh
# Overnight:        nohup bash overnight.sh > overnight.log 2>&1 &
# If out of memory: TRAIN_ARGS="--bs 2 --accum 8" nohup bash overnight.sh > overnight.log 2>&1 &
set -u
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=${DATA:-data_final}
TRAIN_ARGS=${TRAIN_ARGS:-}
PY="uv run python"
mkdir -p runs preds logs
[ -d "$DATA" ] || {
  echo "data dir $DATA not found"
  exit 1
}

# ---------- 1. smoke test of the whole chain (aborts on failure) ----------
echo "[$(date +%T)] smoke test on $DATA"
rm -rf runs/_smoke_* preds/_smoke_*
for v in base ext; do
  $PY train.py --data "$DATA" --variant $v --out runs/_smoke_$v --max_steps 5 $TRAIN_ARGS \
    >logs/smoke_train_$v.log 2>&1 ||
    {
      echo "SMOKE FAILED: logs/smoke_train_$v.log"
      exit 1
    }
  $PY predict.py --data "$DATA" --variant $v --adapter runs/_smoke_$v \
    --out preds/_smoke_$v.jsonl --limit 16 --max_new_tokens 128 \
    >logs/smoke_predict_$v.log 2>&1 ||
    {
      echo "SMOKE FAILED: logs/smoke_predict_$v.log"
      exit 1
    }
done
$PY evaluate.py --base preds/_smoke_base.jsonl --ext preds/_smoke_ext.jsonl \
  >logs/smoke_eval.log 2>&1 || {
  echo "SMOKE FAILED: logs/smoke_eval.log"
  exit 1
}
echo "[$(date +%T)] smoke test passed"
[ "${SMOKE_ONLY:-0}" = "1" ] && exit 0

# ---------- 2. helpers (finished steps are skipped, so re-running resumes) ----------
run_one() { # variant seed
  local v=$1 s=$2 tag="${1}_s${2}"
  if [ ! -f "runs/$tag/adapter_config.json" ]; then
    echo "[$(date +%T)] train $tag"
    $PY train.py --data "$DATA" --variant "$v" --seed "$s" --out "runs/$tag" $TRAIN_ARGS \
      >"logs/train_$tag.log" 2>&1 ||
      {
        echo "  TRAIN FAILED: logs/train_$tag.log"
        return 1
      }
  fi
  if [ ! -f "preds/$tag.jsonl" ]; then
    echo "[$(date +%T)] predict $tag"
    $PY predict.py --data "$DATA" --variant "$v" --adapter "runs/$tag" \
      --out "preds/$tag.jsonl.tmp" >"logs/predict_$tag.log" 2>&1 &&
      mv "preds/$tag.jsonl.tmp" "preds/$tag.jsonl" ||
      {
        echo "  PREDICT FAILED: logs/predict_$tag.log"
        return 1
      }
  fi
}

evaluate() { # reference variant, tested variant; uses every seed where both exist
  local A=() B=()
  for s in 0 1 2; do
    if [ -f "preds/$1_s$s.jsonl" ] && [ -f "preds/$2_s$s.jsonl" ]; then
      A+=("preds/$1_s$s.jsonl")
      B+=("preds/$2_s$s.jsonl")
    fi
  done
  if [ ${#A[@]} -gt 0 ]; then
    $PY evaluate.py --base "${A[@]}" --ext "${B[@]}" >"results_$2_vs_$1.txt" 2>&1
    echo "[$(date +%T)] wrote results_$2_vs_$1.txt"
  fi
}

# ---------- 3. runs in priority order ----------
for s in 0 1 2; do
  run_one base $s
  run_one ext $s
  evaluate base ext
  run_one shuf $s
  evaluate shuf ext
done
echo "[$(date +%T)] all done"
