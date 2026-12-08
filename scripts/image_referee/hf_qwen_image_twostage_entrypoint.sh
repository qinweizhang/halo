#!/usr/bin/env bash
# Two-stage Qwen/Qwen-Image-2.1 post-training & blind bidirectional benchmark on 1x H200 (Hugging Face Jobs):
#   Stage 1 (Flow-SFT warm-start):
#     - Extract 800 unique highest-margin human-preferred edits from /outputs/datasets/editreward_v5/train
#       plus 40 strictly scene-disjoint validation rows from /outputs/datasets/editreward_v5/eval.
#     - Train Flow-Matching LoRA SFT (300 optimizer steps, batch=4 -> 1,200 updates = 1.5 epochs).
#   Stage 2 (On-policy rollouts + FT Referee pair mining + Flow-DPO):
#     - Sample 180 disjoint control prompts from editreward_v5/train x 3 seeds = 540 on-policy edits
#       from the Stage-1 Flow-SFT checkpoint.
#     - Filter swap-consistent (A,B)/(B,A) pairs (min_margin >= 1.0) with jschoormans/ministral3-8b-image-referee-v6-lora.
#     - Train Flow-DPO initialized from Stage-1 Flow-SFT (`init_adapter_path`, so pi_ref = pi_SFT at zero extra VRAM)
#       for 150 optimizer steps (effective batch = 4 pairs -> 600 pair updates), then compose Stage-1 + Stage-2
#       into one standalone PEFT LoRA checkpoint (`compose_peft_lora_adapters`).
#   Stage 3 (Blind position-debiased evaluation):
#     - Evaluate Base vs. Flow-SFT vs. Flow-SFT+DPO on 100 strictly unseen scenes
#       (40 disjoint EditReward eval + 60 external OOD EditScore/EditReward-Bench scenes, 600 bidirectional judgments).
set -euo pipefail

RUN_TAG="${QWEN_IMAGE_RUN_TAG:-twostage_v1}"
ARCHIVE_PATH="/outputs/code/qwen_image_${RUN_TAG}/checkout_tree.tar.gz"
DATA_ROOT="/outputs/datasets/qwen_image_${RUN_TAG}"
SFT_DATA_DIR="${DATA_ROOT}/stage1_flow_sft"
DPO_CONTROLS_DIR="${DATA_ROOT}/stage2_controls"
DPO_CANDIDATES_DIR="${DATA_ROOT}/stage2_candidates"
DPO_RANKED_DIR="${DATA_ROOT}/stage2_ranked"
TRAIN_KEYS_JSON="${DATA_ROOT}/train_source_keys.json"

SFT_CKPT_DIR="/outputs/checkpoints/qwen-image-2.1-flow-sft-${RUN_TAG}"
DPO_DELTA_CKPT_DIR="/outputs/checkpoints/qwen-image-2.1-flow-dpo-delta-${RUN_TAG}"
COMBINED_LORA_DIR="/outputs/checkpoints/qwen-image-2.1-flow-sft-dpo-${RUN_TAG}"
EVAL_OUT_DIR="/outputs/qwen_image_${RUN_TAG}_eval"

SFT_TRAIN_SCENES="${QWEN_IMAGE_SFT_SCENES:-800}"
SFT_EVAL_SCENES="${QWEN_IMAGE_SFT_EVAL_SCENES:-40}"
SFT_STEPS="${QWEN_IMAGE_SFT_STEPS:-300}"

DPO_ROLLOUT_SCENES="${QWEN_IMAGE_DPO_SCENES:-180}"
DPO_NUM_CANDIDATES="${QWEN_IMAGE_DPO_CANDIDATES:-3}"
DPO_MIN_MARGIN="${QWEN_IMAGE_DPO_MIN_MARGIN:-1.0}"
DPO_STEPS="${QWEN_IMAGE_DPO_STEPS:-150}"

GEN_STEPS="${QWEN_IMAGE_GEN_STEPS:-20}"
ID_EVAL_SCENES="${QWEN_IMAGE_ID_EVAL_SCENES:-40}"
OOD_EVAL_SCENES="${QWEN_IMAGE_OOD_EVAL_SCENES:-60}"
REFEREE_MODEL="${QWEN_IMAGE_REFEREE_MODEL:-mistralai/Ministral-3-8B-Instruct-2512-BF16}"
REFEREE_ADAPTER="${QWEN_IMAGE_REFEREE_ADAPTER:-jschoormans/ministral3-8b-image-referee-v6-lora}"

echo "=== [1/7] Overlaying work-qwen-image checkout onto /workspace ==="
rm -rf /workspace/halo /workspace/scripts /workspace/examples
tar -xzf "${ARCHIVE_PATH}" -C /workspace
cd /workspace
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
mkdir -p /outputs/tmp "${DATA_ROOT}" "${EVAL_OUT_DIR}"
export TMPDIR="/outputs/tmp"

python -c "
import halo.models.qwen_image.registration
from halo.models.qwen_image.pipeline_qwen_image import compose_peft_lora_adapters, merge_lora_into_transformer
from halo.trainers.flow_matching import FlowMatchingSFTTrainer, FlowDPOTrainer
print('Overlay verified: two-stage LoRA merge/composition + Flow trainers ready.')
"

SOURCE_ER_DIR="/outputs/datasets/editreward_v5"
if [ ! -d "${SOURCE_ER_DIR}" ]; then
  SOURCE_ER_DIR="/outputs/datasets/editreward_v3"
fi
echo "Using source EditReward dataset: ${SOURCE_ER_DIR}"

echo "=== [2/7] Building disjoint Stage-1 Flow-SFT (${SFT_TRAIN_SCENES} scenes) & Stage-2 Rollout Controls (${DPO_ROLLOUT_SCENES} scenes) ==="
if [ ! -f "${TRAIN_KEYS_JSON}" ]; then
  rm -rf "${SFT_DATA_DIR}" "${DPO_CONTROLS_DIR}"
  python - "${SOURCE_ER_DIR}" "${SFT_DATA_DIR}" "${DPO_CONTROLS_DIR}" "${TRAIN_KEYS_JSON}" "${SFT_TRAIN_SCENES}" "${SFT_EVAL_SCENES}" "${DPO_ROLLOUT_SCENES}" <<'PY'
import io
import json
import sys
from pathlib import Path
from datasets import Dataset, DatasetDict, load_from_disk
from PIL import Image

src_dir = Path(sys.argv[1])
sft_out = Path(sys.argv[2])
ctrl_out = Path(sys.argv[3])
keys_json = Path(sys.argv[4])
n_sft = int(sys.argv[5])
n_sft_eval = int(sys.argv[6])
n_dpo_ctrl = int(sys.argv[7])

ds = load_from_disk(str(src_dir))
train_split = ds["train"]
eval_split = ds["eval"]

def to_jpeg_bytes(raw) -> dict:
    if isinstance(raw, dict) and raw.get("bytes") is not None:
        return {"bytes": raw["bytes"], "path": None}
    im = raw if isinstance(raw, Image.Image) else Image.open(io.BytesIO(raw["bytes"]))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=92)
    return {"bytes": buf.getvalue(), "path": None}

eval_keys = set()
sft_eval_rows = []
for idx in range(len(eval_split)):
    row = eval_split[idx]
    if row.get("order") not in (None, "orig"):
        continue
    k = str(row["source_key"])
    if k in eval_keys:
        continue
    eval_keys.add(k)
    win_idx = 1 if row["winner"] == "left" else 2
    if len(sft_eval_rows) < n_sft_eval:
        sft_eval_rows.append({
            "source_key": k,
            "prompt": str(row["instruction"]).strip(),
            "source_image": to_jpeg_bytes(row["images"][0]),
            "target_image": to_jpeg_bytes(row["images"][win_idx]),
            "margin": round(abs(float(row["left_score"]) - float(row["right_score"])), 3),
        })

best_by_key: dict[str, dict] = {}
for idx in range(len(train_split)):
    row = train_split[idx]
    if row.get("order") not in (None, "orig"):
        continue
    k = str(row["source_key"])
    if k in eval_keys:
        continue
    margin = abs(float(row["left_score"]) - float(row["right_score"]))
    prev = best_by_key.get(k)
    if prev is None or margin > prev["margin"]:
        win_idx = 1 if row["winner"] == "left" else 2
        best_by_key[k] = {
            "source_key": k,
            "prompt": str(row["instruction"]).strip(),
            "source_image": to_jpeg_bytes(row["images"][0]),
            "target_image": to_jpeg_bytes(row["images"][win_idx]),
            "margin": round(margin, 3),
        }

ranked_unique = sorted(best_by_key.values(), key=lambda r: (-r["margin"], r["source_key"]))
print(f"Found {len(ranked_unique)} unique train scenes disjoint from {len(eval_keys)} eval keys.")
if len(ranked_unique) < n_sft + n_dpo_ctrl:
    raise RuntimeError(f"Need {n_sft + n_dpo_ctrl} unique train scenes, found {len(ranked_unique)}")

sft_train_rows = ranked_unique[:n_sft]
dpo_ctrl_rows = [
    {
        "source_key": r["source_key"],
        "prompt": r["prompt"],
        "source_image": r["source_image"],
    }
    for r in ranked_unique[n_sft : n_sft + n_dpo_ctrl]
]

sft_keys = {r["source_key"] for r in sft_train_rows}
dpo_keys = {r["source_key"] for r in dpo_ctrl_rows}
assert sft_keys.isdisjoint(dpo_keys)
assert sft_keys.isdisjoint(eval_keys)
assert dpo_keys.isdisjoint(eval_keys)

DatasetDict({
    "train": Dataset.from_list(sft_train_rows),
    "test": Dataset.from_list(sft_eval_rows),
}).save_to_disk(str(sft_out))
Dataset.from_list(dpo_ctrl_rows).save_to_disk(str(ctrl_out))
keys_json.write_text(json.dumps(sorted(sft_keys | dpo_keys)), encoding="utf-8")
print(
    f"Saved Stage-1 Flow-SFT ({len(sft_train_rows)} train, min_margin={sft_train_rows[-1]['margin']}; "
    f"{len(sft_eval_rows)} test) and {len(dpo_ctrl_rows)} Stage-2 rollout controls."
)
PY
else
  echo "Reusing prepared datasets under ${DATA_ROOT}"
fi

SFT_FINAL_CKPT="${SFT_CKPT_DIR}/checkpoint-${SFT_STEPS}"
echo "=== [3/7] Stage 1: Halo Flow-Matching LoRA SFT (${SFT_STEPS} steps, batch=4) ==="
if [ ! -f "${SFT_FINAL_CKPT}/adapter_model.safetensors" ]; then
  rm -rf "${SFT_CKPT_DIR}"
  cat > /tmp/qwen_image_stage1_sft.yaml <<YAML
model_name_or_path: Qwen/Qwen-Image-2.1
dataset: ${SFT_DATA_DIR}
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

per_device_train_batch_size: 4
per_device_eval_batch_size: 4
gradient_accumulation_steps: 1
max_steps: ${SFT_STEPS}
learning_rate: 1.0e-04
lr_scheduler_type: cosine
warmup_steps: 25
weight_decay: 0.01

output_dir: ${SFT_CKPT_DIR}
eval_strategy: steps
eval_steps: 50
save_strategy: steps
save_steps: ${SFT_STEPS}
save_only_model: true
logging_steps: 10
logging_first_step: true
report_to: none
dataloader_num_workers: 0
seed: 42
YAML
  halo launch flow-sft /tmp/qwen_image_stage1_sft.yaml -n 1
else
  echo "Reusing Stage-1 Flow-SFT checkpoint at ${SFT_FINAL_CKPT}"
fi

echo "=== [4/7] Stage 2a: On-policy candidate rollouts from Stage-1 Flow-SFT (${DPO_ROLLOUT_SCENES} x ${DPO_NUM_CANDIDATES}) ==="
if [ ! -f "${DPO_CANDIDATES_DIR}/generation_meta.json" ]; then
  rm -rf "${DPO_CANDIDATES_DIR}"
  python scripts/inference/generate_qwen_image.py \
    --model Qwen/Qwen-Image-2.1 \
    --adapter_path "${SFT_FINAL_CKPT}" \
    --dataset "${DPO_CONTROLS_DIR}" \
    --prompt_field prompt \
    --source_image_field source_image \
    --num_candidates "${DPO_NUM_CANDIDATES}" \
    --resolution 512 \
    --steps "${GEN_STEPS}" \
    --seed 100 \
    --output "${DPO_CANDIDATES_DIR}"
else
  echo "Reusing Stage-2 candidate rollouts at ${DPO_CANDIDATES_DIR}"
fi

echo "=== [5/7] Stage 2b: Bidirectional FT Referee pair mining (${REFEREE_ADAPTER}, min_margin=${DPO_MIN_MARGIN}) ==="
if [ ! -f "${DPO_RANKED_DIR}/pair_summary.json" ]; then
  rm -rf "${DPO_RANKED_DIR}"
  python scripts/image_referee/build_qwen_image_dpo_pairs.py \
    --candidates "${DPO_CANDIDATES_DIR}/candidates_dataset" \
    --output_dir "${DPO_RANKED_DIR}" \
    --referee_model "${REFEREE_MODEL}" \
    --referee_adapter "${REFEREE_ADAPTER}" \
    --min_margin "${DPO_MIN_MARGIN}" \
    --test_fraction 0.15
fi
cat "${DPO_RANKED_DIR}/pair_summary.json"

DPO_FINAL_CKPT="${DPO_DELTA_CKPT_DIR}/checkpoint-${DPO_STEPS}"
echo "=== [6/7] Stage 2c: Halo Flow-DPO from Stage-1 Flow-SFT (${DPO_STEPS} steps) + Standalone LoRA Composition ==="
if [ ! -f "${COMBINED_LORA_DIR}/adapter_model.safetensors" ]; then
  rm -rf "${DPO_DELTA_CKPT_DIR}" "${COMBINED_LORA_DIR}"
  cat > /tmp/qwen_image_stage2_dpo.yaml <<YAML
model_name_or_path: Qwen/Qwen-Image-2.1
init_adapter_path: ${SFT_FINAL_CKPT}
dataset: ${DPO_RANKED_DIR}/flow_dpo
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

per_device_train_batch_size: 2
per_device_eval_batch_size: 2
gradient_accumulation_steps: 2
max_steps: ${DPO_STEPS}
learning_rate: 3.0e-05
lr_scheduler_type: cosine
warmup_steps: 15
weight_decay: 0.01

output_dir: ${DPO_DELTA_CKPT_DIR}
eval_strategy: steps
eval_steps: 25
save_strategy: steps
save_steps: ${DPO_STEPS}
save_only_model: true
logging_steps: 5
logging_first_step: true
report_to: none
dataloader_num_workers: 0
seed: 42
YAML
  halo launch preference/flow-dpo /tmp/qwen_image_stage2_dpo.yaml -n 1

  python - "${SFT_FINAL_CKPT}" "${DPO_FINAL_CKPT}" "${COMBINED_LORA_DIR}" <<'PY'
import sys
from halo.models.qwen_image.pipeline_qwen_image import compose_peft_lora_adapters

sft_dir, dpo_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
dest = compose_peft_lora_adapters(sft_dir, dpo_dir, out_dir)
print(f"Composed standalone rank-32 Stage-1+Stage-2 PEFT LoRA checkpoint at {dest}")
PY
else
  echo "Reusing composed Stage-1+Stage-2 LoRA checkpoint at ${COMBINED_LORA_DIR}"
fi

echo "=== [7/7] Stage 3: Blind Bidirectional Benchmark on ${ID_EVAL_SCENES} ID + ${OOD_EVAL_SCENES} OOD Scenes ==="
python scripts/image_referee/eval_qwen_image_editing.py \
  --model Qwen/Qwen-Image-2.1 \
  --sft_adapter "${SFT_FINAL_CKPT}" \
  --dpo_adapter "${COMBINED_LORA_DIR}" \
  --id_eval_dataset "${SOURCE_ER_DIR}" \
  --id_scenes "${ID_EVAL_SCENES}" \
  --ood_scenes "${OOD_EVAL_SCENES}" \
  --train_keys_json "${TRAIN_KEYS_JSON}" \
  --resolution 512 \
  --steps "${GEN_STEPS}" \
  --seed 42 \
  --referee_model "${REFEREE_MODEL}" \
  --referee_adapter "${REFEREE_ADAPTER}" \
  --max_gallery_scenes 16 \
  --output_dir "${EVAL_OUT_DIR}"

python - "${SFT_FINAL_CKPT}" "${DPO_FINAL_CKPT}" "${COMBINED_LORA_DIR}" "${DPO_RANKED_DIR}" "${EVAL_OUT_DIR}" <<'PY'
import json
import sys
from pathlib import Path

sft_ckpt, dpo_ckpt, comb_dir, ranked_dir, eval_dir = (Path(p) for p in sys.argv[1:6])
sft_state = json.loads((sft_ckpt / "trainer_state.json").read_text())
dpo_state = json.loads((dpo_ckpt / "trainer_state.json").read_text())
pair_summary = json.loads((ranked_dir / "pair_summary.json").read_text())
eval_summary = json.loads((eval_dir / "eval_results.json").read_text())

bundle = {
    "sft_checkpoint": str(sft_ckpt),
    "dpo_delta_checkpoint": str(dpo_ckpt),
    "combined_lora_checkpoint": str(comb_dir),
    "stage2_pair_summary": pair_summary,
    "flow_sft_log_history": sft_state.get("log_history", []),
    "flow_dpo_log_history": dpo_state.get("log_history", []),
    "benchmark_overall": eval_summary.get("overall", {}),
    "benchmark_by_split": eval_summary.get("by_benchmark", {}),
    "total_eval_scenes": eval_summary.get("total_scenes", 0),
}
(eval_dir / "twostage_summary.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
print("=== TWO-STAGE SUMMARY ===")
print(json.dumps({k: v for k, v in bundle.items() if not k.endswith("_log_history")}, indent=2))
PY

echo "=== QWEN-IMAGE-2.1 TWO-STAGE TRAINING & EVALUATION COMPLETE ==="
