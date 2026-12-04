#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/outputs/code:${PYTHONPATH:-}"
mkdir -p /outputs/code/scripts
ln -sfn /outputs/code/referee /outputs/code/scripts/image_referee
export PYTHONPATH="/outputs/code:${PYTHONPATH}"

MODEL="mistralai/Ministral-3-8B-Instruct-2512-BF16"

echo "=== 1/3 EditReward-Bench OOD Eval: BASE ==="
python -m scripts.image_referee.eval_editreward_bench \
  --model "$MODEL" \
  --num_scenes 80 \
  --output_json /outputs/eval_erbench_base.json

echo "=== 2/3 EditReward-Bench OOD Eval: SFT v4-vision ==="
python -m scripts.image_referee.eval_editreward_bench \
  --model "$MODEL" \
  --adapter_path /outputs/checkpoints/ministral3-8b-editreward-sft-v4-vision/checkpoint-475 \
  --num_scenes 80 \
  --output_json /outputs/eval_erbench_v4.json

echo "=== 3/3 EditReward-Bench OOD Eval: SFT v6-targeted ==="
python -m scripts.image_referee.eval_editreward_bench \
  --model "$MODEL" \
  --adapter_path /outputs/checkpoints/ministral3-8b-editreward-sft-v6-targeted/checkpoint-590 \
  --num_scenes 80 \
  --output_json /outputs/eval_erbench_v6.json

echo "=== ALL EDITREWARD-BENCH EVALS DONE ==="
