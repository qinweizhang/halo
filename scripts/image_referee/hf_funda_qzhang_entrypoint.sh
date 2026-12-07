#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/outputs/code:${PYTHONPATH:-}"
mkdir -p /outputs/code/scripts
ln -sfn /outputs/code/referee /outputs/code/scripts/image_referee
export PYTHONPATH="/outputs/code:${PYTHONPATH}"

MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
BSFT="qzhang/ministral3-8b-image-referee-blender-sft-v1"
BSMPO="qzhang/ministral3-8b-image-referee-blender-smpo-v1"
DATA="/outputs/datasets/funda_huisvijverlaan_15"

echo "=== 1/6 Direct 2-Image Funda Audit: Blender SFT ==="
python -m scripts.image_referee.eval_funda_audit \
  --data_dir "$DATA" --model "$MODEL" --adapter_path "$BSFT" \
  --output_json /outputs/eval_funda_audit_blender_sft.json

echo "=== 2/6 Direct 2-Image Funda Audit: Blender SMPO ==="
python -m scripts.image_referee.eval_funda_audit \
  --data_dir "$DATA" --model "$MODEL" --adapter_path "$BSMPO" \
  --output_json /outputs/eval_funda_audit_blender_smpo.json

echo "=== 3/6 Funda Style-vs-Style: Blender SFT ==="
python -m scripts.image_referee.eval_funda_staging \
  --data_dir "$DATA" --model "$MODEL" --adapter_path "$BSFT" \
  --output_json /outputs/eval_funda_blender_sft.json

echo "=== 4/6 Funda Style-vs-Style: Blender SMPO ==="
python -m scripts.image_referee.eval_funda_staging \
  --data_dir "$DATA" --model "$MODEL" --adapter_path "$BSMPO" \
  --output_json /outputs/eval_funda_blender_smpo.json

echo "=== 5/6 Funda Original-vs-AI: Blender SFT ==="
python -m scripts.image_referee.eval_funda_orig_vs_ai \
  --data_dir "$DATA" --model "$MODEL" --adapter_path "$BSFT" \
  --output_json /outputs/eval_funda_orig_vs_ai_blender_sft.json

echo "=== 6/6 Funda Original-vs-AI: Blender SMPO ==="
python -m scripts.image_referee.eval_funda_orig_vs_ai \
  --data_dir "$DATA" --model "$MODEL" --adapter_path "$BSMPO" \
  --output_json /outputs/eval_funda_orig_vs_ai_blender_smpo.json

echo "=== ALL QZHANG BLENDER SFT & SMPO FUNDA EVALS DONE ==="
