#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/scripts/image_referee
cp -r /outputs/code/referee/* /workspace/scripts/image_referee/

MIXED_DIR="/outputs/datasets/editreward_v6_mixed"
EVAL_DATASET_DIR="/outputs/datasets/editreward_v2"
CKPT_DIR="/outputs/checkpoints/ministral3-8b-editreward-sft-v6-targeted"
CONFIG_PATH="/outputs/code/configs/ministral3-8b-editreward-sft-v6-targeted.yaml"

echo "=== 1/4 Building v6 mixed dataset (4000 EditReward + 1000 controlled MagicBrush-train defects) ==="
if [ ! -f "${MIXED_DIR}/dataset_info.json" ]; then
  python -m scripts.image_referee.build_v6_dataset \
    --editreward_dir /outputs/datasets/editreward_v3/train \
    --output_dir "${MIXED_DIR}" \
    --num_synth_scenes 500 \
    --seed 42
else
  echo "Reusing cached mixed dataset at ${MIXED_DIR}"
fi

echo "=== 2/4 Running Halo 1.3.0 SFT-VLM v6 (all-linear r=32, 5k mixed rows, 590 steps) ==="
halo launch sft "${CONFIG_PATH}" -n 1 -- \
  --report_to=none

echo "=== 3/4 Evaluating SFT-v6-targeted on frozen editreward_v2 (50 unseen scenes x 2 orders) ==="
python -m scripts.image_referee.evaluate \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter_path "${CKPT_DIR}/checkpoint-590" \
  --dataset_dir "${EVAL_DATASET_DIR}" \
  --output_json /outputs/eval_v6_targeted.json

echo "=== 4/4 Evaluating SFT-v6-targeted on MagicBrush-dev synthetic defects & general check ==="
python -m scripts.image_referee.eval_synthetic \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter_path "${CKPT_DIR}/checkpoint-590" \
  --num_scenes 40 \
  --output_json /outputs/eval_synth_v6.json

python -m scripts.image_referee.eval_general \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter_path "${CKPT_DIR}/checkpoint-590" \
  --output_json /outputs/eval_general_v6.json

echo "=== Done! Results saved to /outputs/eval_v6_targeted.json, eval_synth_v6.json, eval_general_v6.json ==="
