#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/scripts/image_referee
cp -r /outputs/code/referee/* /workspace/scripts/image_referee/

TRAIN_DATASET_DIR="/outputs/datasets/editreward_v5"
EVAL_DATASET_DIR="/outputs/datasets/editreward_v2"
CKPT_DIR="/outputs/checkpoints/ministral3-8b-editreward-sft-v5-vision-8k"
CONFIG_PATH="/outputs/code/configs/ministral3-8b-editreward-sft-v5-vision-8k.yaml"

echo "=== 1/4 Building diverse high-margin EditReward-Data v5 (8000 train, >=2000 scenes, margin>=1.5) ==="
if [ ! -d "${TRAIN_DATASET_DIR}/train" ]; then
  python -m scripts.image_referee.dataset \
    --output_dir "${TRAIN_DATASET_DIR}" \
    --max_train 8000 \
    --max_eval 100 \
    --max_image_side 512 \
    --min_margin_train 1.5 \
    --min_margin_eval 1.0 \
    --seed 42
else
  echo "Reusing existing dataset at ${TRAIN_DATASET_DIR}"
fi

echo "=== 2/4 Running Halo 1.3.0 SFT-VLM v5 (all-linear r=64, 8k rows, 950 steps) ==="
halo launch sft "${CONFIG_PATH}" -n 1 -- \
  --report_to=none

echo "=== 3/4 Evaluating SFT-v5-vision-8k on frozen editreward_v2 (50 unseen scenes x 2 orders) ==="
python -m scripts.image_referee.evaluate \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter_path "${CKPT_DIR}/checkpoint-950" \
  --dataset_dir "${EVAL_DATASET_DIR}" \
  --output_json /outputs/eval_v5_vision_8k.json

echo "=== 4/4 Running synthetic defect transfer eval (MagicBrush proportion + color) & general check ==="
if [ ! -f /outputs/eval_synth_base.json ]; then
  python -m scripts.image_referee.eval_synthetic \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --num_scenes 40 \
    --output_json /outputs/eval_synth_base.json
fi
python -m scripts.image_referee.eval_synthetic \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter_path "${CKPT_DIR}/checkpoint-950" \
  --num_scenes 40 \
  --output_json /outputs/eval_synth_v5.json

python -m scripts.image_referee.eval_general \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter_path "${CKPT_DIR}/checkpoint-950" \
  --output_json /outputs/eval_general_v5.json

echo "=== Done! Results saved to /outputs/eval_v5_vision_8k.json, eval_synth_v5.json, eval_general_v5.json ==="
