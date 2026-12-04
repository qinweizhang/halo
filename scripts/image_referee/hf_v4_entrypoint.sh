#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/scripts/image_referee
cp -r /outputs/code/referee/* /workspace/scripts/image_referee/

EVAL_DATASET_DIR="/outputs/datasets/editreward_v2"
CKPT_DIR="/outputs/checkpoints/ministral3-8b-editreward-sft-v4-vision"
CONFIG_PATH="/outputs/code/configs/ministral3-8b-editreward-sft-v4-vision.yaml"

echo "=== 1/4 Reusing cached editreward_v3 (4000 rows, 1005 scenes) & frozen base eval ==="
python - <<'PY'
import json
d = json.load(open("/outputs/eval_v2_base.json"))
print(
    f"Summary: pairwise_accuracy={d['pairwise_accuracy']:.3f} "
    f"({d['correct']}/{d['total']}), parse_rate={d['parse_rate']:.3f}, "
    f"pred_left_rate={d['pred_left_rate']:.3f}, both_ok={d.get('consistent_accuracy')}"
)
PY

echo "=== 2/4 Running Halo 1.3.0 SFT-VLM v4 (all-linear: vision + projector + LM, 475 steps) ==="
halo launch sft "${CONFIG_PATH}" -n 1 -- \
  --report_to=none

echo "=== 3/4 Evaluating SFT-v4-vision on frozen editreward_v2 (50 unseen scenes x 2 orders) ==="
python -m scripts.image_referee.evaluate \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter_path "${CKPT_DIR}/checkpoint-475" \
  --dataset_dir "${EVAL_DATASET_DIR}" \
  --output_json /outputs/eval_v4_vision.json

echo "=== 4/4 Running general-capability regression check (Base vs SFT-v4-vision) ==="
if [ ! -f /outputs/eval_general_base.json ]; then
  python -m scripts.image_referee.eval_general \
    --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --output_json /outputs/eval_general_base.json
fi
python -m scripts.image_referee.eval_general \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter_path "${CKPT_DIR}/checkpoint-475" \
  --output_json /outputs/eval_general_v4_vision.json

echo "=== Done! Results saved to /outputs/eval_v4_vision.json and /outputs/eval_general_v4_vision.json ==="
