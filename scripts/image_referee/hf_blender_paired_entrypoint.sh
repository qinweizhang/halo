#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/outputs/code:${PYTHONPATH:-}"
mkdir -p /outputs/code/scripts
ln -sfn /outputs/code/referee /outputs/code/scripts/image_referee
export PYTHONPATH="/outputs/code:${PYTHONPATH}"

MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
V6="jschoormans/ministral3-8b-image-referee-v6-lora"

SIMPLE_REPO="qzhang/blender-proportion-benchmark-simple-v1"
SIMPLE_REV="8ac55bb603123a5dd7894fc047ae8d1ec9cfd69b"
HARDER_REPO="qzhang/blender-proportion-benchmark-harder-v1"
HARDER_REV="9ba6708af018b26edc2f4925bbda7d6d96b821cd"

echo "=== 1/4 Paired Blender Step 1 (Simple 100): BASE (fix_mistral_regex=True) ==="
python -m scripts.image_referee.eval_blender_hf \
  --dataset_repo "$SIMPLE_REPO" --revision "$SIMPLE_REV" \
  --model "$MODEL" \
  --output_json /outputs/eval_blender_paired_step1_base.json

echo "=== 2/4 Paired Blender Step 1 (Simple 100): SFT v6-targeted (fix_mistral_regex=True) ==="
python -m scripts.image_referee.eval_blender_hf \
  --dataset_repo "$SIMPLE_REPO" --revision "$SIMPLE_REV" \
  --model "$MODEL" --adapter_path "$V6" \
  --output_json /outputs/eval_blender_paired_step1_v6.json

echo "=== 3/4 Paired Blender Step 2 (Harder 100): BASE (fix_mistral_regex=True) ==="
python -m scripts.image_referee.eval_blender_hf \
  --dataset_repo "$HARDER_REPO" --revision "$HARDER_REV" \
  --model "$MODEL" \
  --output_json /outputs/eval_blender_paired_step2_base.json

echo "=== 4/4 Paired Blender Step 2 (Harder 100): SFT v6-targeted (fix_mistral_regex=True) ==="
python -m scripts.image_referee.eval_blender_hf \
  --dataset_repo "$HARDER_REPO" --revision "$HARDER_REV" \
  --model "$MODEL" --adapter_path "$V6" \
  --output_json /outputs/eval_blender_paired_step2_v6.json

echo "=== ALL PAIRED BLENDER EVALS DONE ==="
