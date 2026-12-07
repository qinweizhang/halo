#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/outputs/code:${PYTHONPATH:-}"
mkdir -p /outputs/code/scripts
ln -sfn /outputs/code/referee /outputs/code/scripts/image_referee
export PYTHONPATH="/outputs/code:${PYTHONPATH}"

MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
V6="jschoormans/ministral3-8b-image-referee-v6-lora"
DATA="/outputs/datasets/funda_huisvijverlaan_15"

echo "=== 1/2 Funda Original vs AI-Staged: BASE ==="
python -m scripts.image_referee.eval_funda_orig_vs_ai \
  --data_dir "$DATA" --model "$MODEL" \
  --output_json /outputs/eval_funda_orig_vs_ai_base.json

echo "=== 2/2 Funda Original vs AI-Staged: SFT v6-targeted ==="
python -m scripts.image_referee.eval_funda_orig_vs_ai \
  --data_dir "$DATA" --model "$MODEL" --adapter_path "$V6" \
  --output_json /outputs/eval_funda_orig_vs_ai_v6.json

echo "=== FUNDA ORIG VS AI DONE ==="
