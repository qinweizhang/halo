#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/scripts/image_referee
cp -r /outputs/code/referee/* /workspace/scripts/image_referee/

MERGED_DIR="/outputs/merged/ministral3-8b-sft-v3"
SFT_ADAPTER="/outputs/checkpoints/ministral3-8b-editreward-sft-v3/checkpoint-475"
SMPO_DATASET="/outputs/datasets/editreward_v3_smpo"
SMPO_CONFIG="/outputs/code/configs_pref/smpo-ministral3-8b-editreward-v1.yaml"
SMPO_CKPT="/outputs/checkpoints/ministral3-8b-editreward-smpo-v1/checkpoint-250"
EVAL_DATASET="/outputs/datasets/editreward_v2"

echo "=== 1/4 Merging SFT v3b LoRA onto Ministral-3-8B ==="
if [ ! -f "${MERGED_DIR}/config.json" ]; then
  python - <<'PY'
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base_id = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
adapter = "/outputs/checkpoints/ministral3-8b-editreward-sft-v3/checkpoint-475"
out_dir = "/outputs/merged/ministral3-8b-sft-v3"

processor = AutoProcessor.from_pretrained(base_id)
model = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(model, adapter)
model = model.merge_and_unload()
model.save_pretrained(out_dir, safe_serialization=True)
processor.save_pretrained(out_dir)
print(f"Merged SFT v3b model saved to {out_dir}")
PY
else
  echo "Reusing merged SFT v3b model at ${MERGED_DIR}"
fi

echo "=== 2/4 Building Halo VLM SMPO preference dataset from cached editreward_v3 ==="
if [ ! -f "${SMPO_DATASET}/dataset_info.json" ]; then
  python -m scripts.image_referee.build_smpo_dataset \
    --input_dir /outputs/datasets/editreward_v3/train \
    --output_dir "${SMPO_DATASET}"
else
  echo "Reusing cached SMPO dataset at ${SMPO_DATASET}"
fi

echo "=== 3/4 Running Stage 2 Halo 1.3.0 VLM SMPO (250 steps, lr=2e-5, beta=1.0) ==="
halo launch smpo "${SMPO_CONFIG}" -n 1 -- \
  --report_to=none

echo "=== 4/4 Evaluating SFT-v3 + SMPO-v1 on frozen editreward_v2 (50 unseen scenes x 2 orders) ==="
python -m scripts.image_referee.evaluate \
  --model "${MERGED_DIR}" \
  --adapter_path "${SMPO_CKPT}" \
  --dataset_dir "${EVAL_DATASET}" \
  --output_json /outputs/eval_v3_smpo.json

echo "=== Done! Results saved to /outputs/eval_v3_smpo.json ==="
