#!/usr/bin/env bash
# End-to-end Hugging Face Jobs H200 smoke pipeline for Qwen/Qwen-Image-2.1:
#   1. Overlay work-qwen-image onto /workspace inside public.ecr.aws/whitecircle/halo:hopper-1.3.0
#   2. Extract unique control images + editing instructions from /outputs/datasets/editreward_v3
#   3. Sample 3 candidate edits per control image with base Qwen/Qwen-Image-2.1
#   4. Rank pairs in both orders with our FT Image Referee (jschoormans/ministral3-8b-image-referee-v6-lora)
#   5. Run short Halo Flow-Matching LoRA SFT (halo launch flow-sft, 10 steps)
#   6. Run short Halo Flow-DPO LoRA preference optimization (halo launch preference/flow-dpo, 10 steps)
#   7. Reload both trained LoRA adapters into QwenImage21Pipeline and render before/after verification PNGs
set -euo pipefail

OVERLAY_DIR="/outputs/code/qwen_image_smoke/overlay"
CONTROLS_DIR="/outputs/datasets/qwen_image_smoke_controls"
CANDIDATES_DIR="/outputs/datasets/qwen_image_smoke_candidates"
RANKED_DIR="/outputs/datasets/qwen_image_smoke_ranked"
SFT_CKPT_DIR="/outputs/checkpoints/qwen-image-2.1-flow-sft-smoke"
DPO_CKPT_DIR="/outputs/checkpoints/qwen-image-2.1-flow-dpo-smoke"
EVAL_OUT_DIR="/outputs/qwen_image_smoke_eval"

NUM_SCENES="${QWEN_IMAGE_SMOKE_SCENES:-16}"
NUM_CANDIDATES="${QWEN_IMAGE_SMOKE_CANDIDATES:-3}"
GEN_STEPS="${QWEN_IMAGE_SMOKE_GEN_STEPS:-20}"
TRAIN_STEPS="${QWEN_IMAGE_SMOKE_TRAIN_STEPS:-10}"
REFEREE_MODEL="${QWEN_IMAGE_REFEREE_MODEL:-mistralai/Ministral-3-8B-Instruct-2512-BF16}"
REFEREE_ADAPTER="${QWEN_IMAGE_REFEREE_ADAPTER:-jschoormans/ministral3-8b-image-referee-v6-lora}"

echo "=== [1/7] Overlaying work-qwen-image onto /workspace ==="
cp -rf "${OVERLAY_DIR}/halo/." /workspace/halo/
cp -rf "${OVERLAY_DIR}/scripts/." /workspace/scripts/
cp -rf "${OVERLAY_DIR}/examples/." /workspace/examples/
cd /workspace
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
mkdir -p /outputs/tmp "${EVAL_OUT_DIR}"
export TMPDIR="/outputs/tmp"

python -c "
import halo.models.qwen_image.registration
from halo.models.qwen_image.modeling_qwen_image import QwenImage21Transformer2DModel
from halo.trainers.flow_matching import FlowMatchingSFTTrainer, FlowDPOTrainer
print('Overlay verified: QwenImage21Transformer2DModel, FlowMatchingSFTTrainer, FlowDPOTrainer ready.')
"

echo "=== [2/7] Extracting ${NUM_SCENES} unique control images from EditReward dataset ==="
rm -rf "${CONTROLS_DIR}"
python - "${CONTROLS_DIR}" "${NUM_SCENES}" "${EVAL_OUT_DIR}" <<'PY'
import io
import json
import sys
from pathlib import Path
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from PIL import Image

controls_dir = Path(sys.argv[1])
num_scenes = int(sys.argv[2])
eval_out_dir = Path(sys.argv[3])

source_ds = None
for candidate_path in ("/outputs/datasets/editreward_v3", "/outputs/datasets/editreward_v2"):
    p = Path(candidate_path)
    if p.exists():
        loaded = load_from_disk(str(p))
        source_ds = loaded["train"] if isinstance(loaded, DatasetDict) else loaded
        print(f"Loaded existing EditReward dataset from {p} ({len(source_ds)} rows)")
        break

rows = []
seen_keys = set()
if source_ds is not None:
    for idx in range(len(source_ds)):
        row = source_ds[idx]
        if row.get("order") not in (None, "orig"):
            continue
        key = str(row.get("source_key", idx))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        src_pil = row["images"][0]
        if not isinstance(src_pil, Image.Image):
            src_pil = Image.open(io.BytesIO(src_pil["bytes"]))
        buf = io.BytesIO()
        src_pil.convert("RGB").save(buf, format="JPEG", quality=92)
        rows.append({
            "source_key": key,
            "prompt": str(row["instruction"]).strip(),
            "source_image": {"bytes": buf.getvalue(), "path": None},
        })
        if len(rows) == 1:
            src_pil.convert("RGB").save(eval_out_dir / "sample_0_source.png")
            (eval_out_dir / "sample_0_prompt.txt").write_text(rows[0]["prompt"], encoding="utf-8")
        if len(rows) >= num_scenes:
            break
else:
    stream = load_dataset("TIGER-Lab/EditReward-Data", split="train", streaming=True)
    for idx, row in enumerate(stream):
        key = str(row.get("key", idx))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        src_pil = row["source_img"].convert("RGB")
        buf = io.BytesIO()
        src_pil.save(buf, format="JPEG", quality=92)
        rows.append({
            "source_key": key,
            "prompt": str(row["instruction"]).strip(),
            "source_image": {"bytes": buf.getvalue(), "path": None},
        })
        if len(rows) == 1:
            src_pil.save(eval_out_dir / "sample_0_source.png")
            (eval_out_dir / "sample_0_prompt.txt").write_text(rows[0]["prompt"], encoding="utf-8")
        if len(rows) >= num_scenes:
            break

Dataset.from_list(rows).save_to_disk(str(controls_dir))
print(f"Saved {len(rows)} unique control scenes to {controls_dir}")
PY

echo "=== [3/7] Generating ${NUM_CANDIDATES} Qwen-Image-2.1 candidate edits per control image ==="
rm -rf "${CANDIDATES_DIR}"
python scripts/inference/generate_qwen_image.py \
  --model Qwen/Qwen-Image-2.1 \
  --dataset "${CONTROLS_DIR}" \
  --prompt_field prompt \
  --source_image_field source_image \
  --num_candidates "${NUM_CANDIDATES}" \
  --resolution 512 \
  --steps "${GEN_STEPS}" \
  --seed 42 \
  --output "${CANDIDATES_DIR}"

echo "=== [4/7] Ranking candidates in both orders with FT referee (${REFEREE_ADAPTER}) ==="
rm -rf "${RANKED_DIR}"
python scripts/image_referee/build_qwen_image_dpo_pairs.py \
  --candidates "${CANDIDATES_DIR}/candidates_dataset" \
  --output_dir "${RANKED_DIR}" \
  --referee_model "${REFEREE_MODEL}" \
  --referee_adapter "${REFEREE_ADAPTER}" \
  --min_margin 0.0 \
  --test_fraction 0.2
cat "${RANKED_DIR}/pair_summary.json"

python - "${RANKED_DIR}" <<'PY'
import json
import sys
from pathlib import Path

ranked = Path(sys.argv[1])
summary = json.loads((ranked / "pair_summary.json").read_text())
if summary["dpo_pairs"] < 3:
    raise RuntimeError(f"Too few swap-consistent pairs ({summary['dpo_pairs']}) for train/eval split.")
PY

echo "=== [5/7] Short Halo Flow-Matching LoRA SFT run (${TRAIN_STEPS} steps) ==="
rm -rf "${SFT_CKPT_DIR}"
cat > /tmp/qwen_image_flow_sft_smoke.yaml <<YAML
model_name_or_path: Qwen/Qwen-Image-2.1
dataset: ${RANKED_DIR}/flow_sft
test_size: 0.2
resolution: 512
cache_latents: true

use_peft: true
lora_r: 16
lora_alpha: 32
lora_target_modules:
  - to_q
  - to_k
  - to_v
  - to_out.0
  - proj
  - gate_layer
  - out

per_device_train_batch_size: 2
per_device_eval_batch_size: 1
gradient_accumulation_steps: 1
max_steps: ${TRAIN_STEPS}
learning_rate: 1.0e-04
lr_scheduler_type: cosine
warmup_steps: 2

output_dir: ${SFT_CKPT_DIR}
eval_strategy: steps
eval_steps: 5
save_strategy: steps
save_steps: ${TRAIN_STEPS}
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 0
YAML

halo launch flow-sft /tmp/qwen_image_flow_sft_smoke.yaml -n 1

echo "=== [6/7] Short Halo Flow-DPO LoRA preference run (${TRAIN_STEPS} steps) ==="
rm -rf "${DPO_CKPT_DIR}"
cat > /tmp/qwen_image_flow_dpo_smoke.yaml <<YAML
model_name_or_path: Qwen/Qwen-Image-2.1
dataset: ${RANKED_DIR}/flow_dpo
test_size: 0.2
resolution: 512
cache_latents: true

beta: 500.0
sft_loss_weight: 0.1

use_peft: true
lora_r: 16
lora_alpha: 32
lora_target_modules:
  - to_q
  - to_k
  - to_v
  - to_out.0
  - proj
  - gate_layer
  - out

per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 2
max_steps: ${TRAIN_STEPS}
learning_rate: 5.0e-05
lr_scheduler_type: cosine
warmup_steps: 2

output_dir: ${DPO_CKPT_DIR}
eval_strategy: steps
eval_steps: 5
save_strategy: steps
save_steps: ${TRAIN_STEPS}
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 0
YAML

halo launch preference/flow-dpo /tmp/qwen_image_flow_dpo_smoke.yaml -n 1

echo "=== [7/7] Verifying post-training inference with saved Flow-SFT & Flow-DPO LoRA checkpoints ==="
SAMPLE_PROMPT="$(cat "${EVAL_OUT_DIR}/sample_0_prompt.txt")"
python scripts/inference/generate_qwen_image.py \
  --model Qwen/Qwen-Image-2.1 \
  --image "${EVAL_OUT_DIR}/sample_0_source.png" \
  --prompt "${SAMPLE_PROMPT}" \
  --resolution 512 --steps "${GEN_STEPS}" --seed 42 \
  --output "${EVAL_OUT_DIR}/sample_0_base.png"

python scripts/inference/generate_qwen_image.py \
  --model Qwen/Qwen-Image-2.1 \
  --adapter_path "${SFT_CKPT_DIR}/checkpoint-${TRAIN_STEPS}" \
  --image "${EVAL_OUT_DIR}/sample_0_source.png" \
  --prompt "${SAMPLE_PROMPT}" \
  --resolution 512 --steps "${GEN_STEPS}" --seed 42 \
  --output "${EVAL_OUT_DIR}/sample_0_flow_sft.png"

python scripts/inference/generate_qwen_image.py \
  --model Qwen/Qwen-Image-2.1 \
  --adapter_path "${DPO_CKPT_DIR}/checkpoint-${TRAIN_STEPS}" \
  --image "${EVAL_OUT_DIR}/sample_0_source.png" \
  --prompt "${SAMPLE_PROMPT}" \
  --resolution 512 --steps "${GEN_STEPS}" --seed 42 \
  --output "${EVAL_OUT_DIR}/sample_0_flow_dpo.png"

python - "${RANKED_DIR}" "${SFT_CKPT_DIR}" "${DPO_CKPT_DIR}" "${EVAL_OUT_DIR}" "${TRAIN_STEPS}" <<'PY'
import json
import sys
from pathlib import Path

ranked_dir, sft_dir, dpo_dir, eval_dir = (Path(p) for p in sys.argv[1:5])
steps = int(sys.argv[5])

pair_summary = json.loads((ranked_dir / "pair_summary.json").read_text())
sft_state = json.loads((sft_dir / f"checkpoint-{steps}" / "trainer_state.json").read_text())
dpo_state = json.loads((dpo_dir / f"checkpoint-{steps}" / "trainer_state.json").read_text())

report = {
    "pair_summary": pair_summary,
    "flow_sft_checkpoint": str(sft_dir / f"checkpoint-{steps}"),
    "flow_sft_log_history": sft_state.get("log_history", []),
    "flow_dpo_checkpoint": str(dpo_dir / f"checkpoint-{steps}"),
    "flow_dpo_log_history": dpo_state.get("log_history", []),
    "sample_prompt": (eval_dir / "sample_0_prompt.txt").read_text().strip(),
    "sample_images": [
        str(eval_dir / "sample_0_source.png"),
        str(eval_dir / "sample_0_base.png"),
        str(eval_dir / "sample_0_flow_sft.png"),
        str(eval_dir / "sample_0_flow_dpo.png"),
    ],
}
out_file = eval_dir / "smoke_summary.json"
out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
PY

echo "=== QWEN-IMAGE-2.1 END-TO-END SMOKE RUN COMPLETE ==="
