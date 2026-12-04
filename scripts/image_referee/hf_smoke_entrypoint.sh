#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/scripts/image_referee
cp -r /outputs/code/referee/* /workspace/scripts/image_referee/

TRAIN_DATASET_DIR="/outputs/datasets/editreward_v3"
EVAL_DATASET_DIR="/outputs/datasets/editreward_v2"
CKPT_DIR="/outputs/checkpoints/ministral3-8b-editreward-sft-v3"
CONFIG_PATH="/outputs/code/configs/ministral3-8b-editreward-sft-v3.yaml"

echo "=== 1/4 Building diverse high-margin EditReward-Data v3 (4000 train, margin>=2.0) ==="
if [ ! -d "${TRAIN_DATASET_DIR}/train" ]; then
  python -m scripts.image_referee.dataset \
    --output_dir "${TRAIN_DATASET_DIR}" \
    --max_train 4000 \
    --max_eval 100 \
    --max_image_side 512 \
    --min_margin_train 2.0 \
    --min_margin_eval 1.0 \
    --seed 42
else
  echo "Reusing existing dataset at ${TRAIN_DATASET_DIR}"
fi

echo "=== 2/4 Reusing frozen BASE eval on editreward_v2 (50 unseen scenes x 2 orders) ==="
python - <<'PY'
import json
d = json.load(open("/outputs/eval_v2_base.json"))
print(
    f"Summary: pairwise_accuracy={d['pairwise_accuracy']:.3f} "
    f"({d['correct']}/{d['total']}), parse_rate={d['parse_rate']:.3f}, "
    f"pred_left_rate={d['pred_left_rate']:.3f}, both_ok={d.get('consistent_accuracy')}"
)
PY

echo "=== 3/4 Running Halo 1.3.0 SFT-VLM LoRA v3 (475 steps, 4k rows, r=64, lr=3e-5) ==="
halo launch sft "${CONFIG_PATH}" -n 1 -- \
  --report_to=none

echo "=== 4/4 Evaluating SFT-LoRA v3 on frozen editreward_v2 (50 unseen scenes x 2 orders) ==="
python -m scripts.image_referee.evaluate \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter_path "${CKPT_DIR}/checkpoint-475" \
  --dataset_dir "${EVAL_DATASET_DIR}" \
  --output_json /outputs/eval_v3_sft.json

echo "=== Done! Results saved to /outputs/eval_v3_sft.json ==="
