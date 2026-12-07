#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/outputs/code:${PYTHONPATH:-}"
mkdir -p /outputs/code/scripts
ln -sfn /outputs/code/referee /outputs/code/scripts/image_referee
export PYTHONPATH="/outputs/code:${PYTHONPATH}"

MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"
V6="/outputs/checkpoints/ministral3-8b-editreward-sft-v6-targeted/checkpoint-590"
V4="/outputs/checkpoints/ministral3-8b-editreward-sft-v4-vision/checkpoint-475"

SIMPLE_REPO="qzhang/blender-proportion-benchmark-simple-v1"
SIMPLE_REV="8ac55bb603123a5dd7894fc047ae8d1ec9cfd69b"
HARDER_REPO="qzhang/blender-proportion-benchmark-harder-v1"
HARDER_REV="9ba6708af018b26edc2f4925bbda7d6d96b821cd"

echo "=== 1/4 SFT v6-targeted on Blender Step 1 (Simple 100 scenes) ==="
python -m scripts.image_referee.eval_blender_hf \
  --dataset_repo "$SIMPLE_REPO" --revision "$SIMPLE_REV" \
  --model "$MODEL" --adapter_path "$V6" \
  --output_json /outputs/eval_blender_step1_v6.json

echo "=== 2/4 SFT v6-targeted on Blender Step 2 (Harder Furnished 100 scenes) ==="
python -m scripts.image_referee.eval_blender_hf \
  --dataset_repo "$HARDER_REPO" --revision "$HARDER_REV" \
  --model "$MODEL" --adapter_path "$V6" \
  --output_json /outputs/eval_blender_step2_v6.json

echo "=== 3/4 SFT v4-vision on Blender Step 1 (Simple 100 scenes) ==="
python -m scripts.image_referee.eval_blender_hf \
  --dataset_repo "$SIMPLE_REPO" --revision "$SIMPLE_REV" \
  --model "$MODEL" --adapter_path "$V4" \
  --output_json /outputs/eval_blender_step1_v4.json

echo "=== 4/4 SFT v4-vision on Blender Step 2 (Harder Furnished 100 scenes) ==="
python -m scripts.image_referee.eval_blender_hf \
  --dataset_repo "$HARDER_REPO" --revision "$HARDER_REV" \
  --model "$MODEL" --adapter_path "$V4" \
  --output_json /outputs/eval_blender_step2_v4.json

echo "=== ALL BLENDER EVALS DONE ==="
