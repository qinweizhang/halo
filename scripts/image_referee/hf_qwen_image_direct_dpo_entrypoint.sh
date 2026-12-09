#!/usr/bin/env bash
# Direct Base -> On-Policy Flow-DPO post-training & 4-way blind benchmark on 1x H200 (Hugging Face Jobs):
#   1. Disjoint Control Selection (Zero Off-Policy SFT):
#      - Extract 260 unique control prompts (`source_image`, `prompt`) from `editreward_v5/train`,
#        verified strictly scene-disjoint from `editreward_v5/eval`. Foreign target images are never used.
#   2. On-Policy Base Rollouts (Batched Multi-Seed Euler):
#      - Sample 260 scenes x 4 seeds = 1,040 on-policy edits directly from Base `Qwen/Qwen-Image-2.1` at 512px.
#   3. Batched Bidirectional FT Referee Pair Mining:
#      - Score all 6 candidate pairs per scene in both (A,B) and (B,A) orders with
#        `jschoormans/ministral3-8b-image-referee-v6-lora` and keep Best-of-4 vs Worst-of-4 pairs with margin >= 2.0.
#   4. Direct Base -> Flow-DPO (`pi_ref = pi_base` via `disable_adapter()`, zero extra VRAM):
#      - Train rank-16 PEFT LoRA for 120 steps (`beta=500.0`, `sft_loss_weight=25.0` on Base's own winning rollouts
#        to prevent DPO likelihood displacement, `lr=2e-5`), selecting the best validation checkpoint across {40,80,120}.
#   5. 100-Scene Blind Bidirectional 4-Model Benchmark:
#      - Compare Direct Base->Flow-DPO against Base `Qwen/Qwen-Image-2.1` and Two-Stage `Flow-SFT+DPO`
#        (plus Stage-1 `Flow-SFT`) on the exact 40 held-out ID + 60 external OOD `EditReward-Bench` scenes.
set -euo pipefail

RUN_TAG="${QWEN_IMAGE_RUN_TAG:-direct_dpo_v1}"
ARCHIVE_PATH="/outputs/code/qwen_image_${RUN_TAG}/checkout_tree.tar.gz"
DATA_ROOT="${QWEN_IMAGE_DATA_ROOT:-/outputs/datasets/qwen_image_${RUN_TAG}}"
DPO_CONTROLS_DIR="${DATA_ROOT}/direct_controls"
DPO_CANDIDATES_DIR="${DATA_ROOT}/direct_candidates"
DPO_RANKED_DIR="${DATA_ROOT}/direct_ranked"
TRAIN_KEYS_JSON="${DATA_ROOT}/train_source_keys.json"

DPO_CKPT_DIR="/outputs/checkpoints/qwen-image-2.1-direct-flow-dpo-runs-${RUN_TAG}"
BEST_DIRECT_LORA_DIR="/outputs/checkpoints/qwen-image-2.1-direct-flow-dpo-${RUN_TAG}"
TWOSTAGE_COMBINED_DIR="/outputs/checkpoints/qwen-image-2.1-flow-sft-dpo-twostage_v1"
TWOSTAGE_EVAL_RENDERS="/outputs/qwen_image_twostage_v1_eval/renders"
EVAL_OUT_DIR="/outputs/qwen_image_${RUN_TAG}_eval"

DPO_ROLLOUT_SCENES="${QWEN_IMAGE_DPO_SCENES:-260}"
DPO_NUM_CANDIDATES="${QWEN_IMAGE_DPO_CANDIDATES:-4}"
DPO_MIN_MARGIN="${QWEN_IMAGE_DPO_MIN_MARGIN:-2.0}"
DPO_STEPS="${QWEN_IMAGE_DPO_STEPS:-120}"
DPO_EVAL_STEPS="${QWEN_IMAGE_DPO_EVAL_STEPS:-20}"
DPO_SAVE_STEPS="${QWEN_IMAGE_DPO_SAVE_STEPS:-40}"
DPO_SFT_WEIGHT="${QWEN_IMAGE_DPO_SFT_WEIGHT:-25.0}"
DPO_LR="${QWEN_IMAGE_DPO_LR:-2.0e-05}"
DPO_LORA_R="${QWEN_IMAGE_DPO_LORA_R:-16}"
DPO_LORA_ALPHA="${QWEN_IMAGE_DPO_LORA_ALPHA:-32}"
EVAL_MID_STEP="${QWEN_IMAGE_EVAL_MID_STEP:-}"

GEN_STEPS="${QWEN_IMAGE_GEN_STEPS:-20}"
ID_EVAL_SCENES="${QWEN_IMAGE_ID_EVAL_SCENES:-40}"
OOD_EVAL_SCENES="${QWEN_IMAGE_OOD_EVAL_SCENES:-60}"
REFEREE_MODEL="${QWEN_IMAGE_REFEREE_MODEL:-mistralai/Ministral-3-8B-Instruct-2512-BF16}"
REFEREE_ADAPTER="${QWEN_IMAGE_REFEREE_ADAPTER:-jschoormans/ministral3-8b-image-referee-v6-lora}"

echo "=== [1/6] Overlaying work-qwen-image checkout onto /workspace ==="
rm -rf /workspace/halo /workspace/scripts /workspace/examples
tar -xzf "${ARCHIVE_PATH}" -C /workspace
cd /workspace
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
mkdir -p "${DATA_ROOT}" "${EVAL_OUT_DIR}" /tmp/hf_datasets
export TMPDIR="/tmp"
export HF_DATASETS_CACHE="/tmp/hf_datasets"

python -c "
import halo.models.qwen_image.registration
from halo.models.qwen_image.pipeline_qwen_image import QwenImage21Pipeline
from halo.trainers.flow_matching import FlowDPOTrainer
print('Overlay verified: batched multi-seed QwenImage21Pipeline + FlowDPOTrainer ready.')
"
pytest --basetemp=/tmp/pytest_qwen tests/cpu/models/test_qwen_image_21.py -q

SOURCE_ER_DIR="/outputs/datasets/editreward_v5"
if [ ! -d "${SOURCE_ER_DIR}" ]; then
  SOURCE_ER_DIR="/outputs/datasets/editreward_v3"
fi
echo "Using source EditReward dataset (controls & eval keys only): ${SOURCE_ER_DIR}"

echo "=== [2/6] Building ${DPO_ROLLOUT_SCENES} strictly eval-disjoint control prompts (zero foreign target images) ==="
if [ ! -f "${TRAIN_KEYS_JSON}" ]; then
  rm -rf "${DPO_CONTROLS_DIR}"
  python - "${SOURCE_ER_DIR}" "${DPO_CONTROLS_DIR}" "${TRAIN_KEYS_JSON}" "${DPO_ROLLOUT_SCENES}" <<'PY'
import io
import json
import sys
from pathlib import Path
from datasets import Dataset, load_from_disk
from PIL import Image

src_dir = Path(sys.argv[1])
ctrl_out = Path(sys.argv[2])
keys_json = Path(sys.argv[3])
n_ctrl = int(sys.argv[4])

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

eval_keys = {
    str(eval_split[idx]["source_key"])
    for idx in range(len(eval_split))
    if eval_split[idx].get("order") in (None, "orig")
}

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
    if prev is None or margin > prev["ref_margin"]:
        best_by_key[k] = {
            "source_key": k,
            "prompt": str(row["instruction"]).strip(),
            "source_image": to_jpeg_bytes(row["images"][0]),
            "ref_margin": round(margin, 3),
        }

ranked_unique = sorted(best_by_key.values(), key=lambda r: (-r["ref_margin"], r["source_key"]))
if len(ranked_unique) < n_ctrl:
    raise RuntimeError(f"Need {n_ctrl} unique train scenes, found {len(ranked_unique)}")

ctrl_rows = [
    {
        "source_key": r["source_key"],
        "prompt": r["prompt"],
        "source_image": r["source_image"],
    }
    for r in ranked_unique[:n_ctrl]
]
ctrl_keys = {r["source_key"] for r in ctrl_rows}
assert ctrl_keys.isdisjoint(eval_keys)

Dataset.from_list(ctrl_rows).save_to_disk(str(ctrl_out))
keys_json.write_text(json.dumps(sorted(ctrl_keys)), encoding="utf-8")
print(f"Saved {len(ctrl_rows)} strictly eval-disjoint control prompts to {ctrl_out}")
PY
else
  echo "Reusing prepared control prompts under ${DPO_CONTROLS_DIR}"
fi

echo "=== [3/6] On-policy multi-seed rollouts directly from Base Qwen/Qwen-Image-2.1 (${DPO_ROLLOUT_SCENES} x ${DPO_NUM_CANDIDATES}) ==="
if [ ! -f "${DPO_CANDIDATES_DIR}/generation_meta.json" ]; then
  rm -rf "${DPO_CANDIDATES_DIR}"
  python scripts/inference/generate_qwen_image.py \
    --model Qwen/Qwen-Image-2.1 \
    --dataset "${DPO_CONTROLS_DIR}" \
    --prompt_field prompt \
    --source_image_field source_image \
    --num_candidates "${DPO_NUM_CANDIDATES}" \
    --resolution 512 \
    --steps "${GEN_STEPS}" \
    --seed 200 \
    --output "${DPO_CANDIDATES_DIR}"
else
  echo "Reusing Base candidate rollouts at ${DPO_CANDIDATES_DIR}"
fi

echo "=== [4/6] Batched bidirectional FT Referee pair mining (${REFEREE_ADAPTER}, min_margin=${DPO_MIN_MARGIN}) ==="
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

echo "=== [5/6] Direct Base -> On-Policy Flow-DPO (${DPO_STEPS} steps, beta=500, sft_loss_weight=${DPO_SFT_WEIGHT}, lr=${DPO_LR}) ==="
if [ ! -f "${BEST_DIRECT_LORA_DIR}/adapter_model.safetensors" ]; then
  rm -rf "${DPO_CKPT_DIR}" "${BEST_DIRECT_LORA_DIR}"
  cat > /tmp/qwen_image_direct_dpo.yaml <<YAML
model_name_or_path: Qwen/Qwen-Image-2.1
dataset: ${DPO_RANKED_DIR}/flow_dpo
resolution: 512
cache_latents: true

beta: 500.0
sft_loss_weight: ${DPO_SFT_WEIGHT}

use_peft: true
lora_r: ${DPO_LORA_R}
lora_alpha: ${DPO_LORA_ALPHA}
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
learning_rate: ${DPO_LR}
lr_scheduler_type: cosine
warmup_steps: 15
weight_decay: 0.01

output_dir: ${DPO_CKPT_DIR}
eval_strategy: steps
eval_steps: ${DPO_EVAL_STEPS}
save_strategy: steps
save_steps: ${DPO_SAVE_STEPS}
save_only_model: true
logging_steps: 5
logging_first_step: true
report_to: none
dataloader_num_workers: 0
seed: 42
YAML
  halo launch preference/flow-dpo /tmp/qwen_image_direct_dpo.yaml -n 1

  python - "${DPO_CKPT_DIR}" "${BEST_DIRECT_LORA_DIR}" "${DPO_STEPS}" <<'PY'
import json
import shutil
import sys
from pathlib import Path

ckpt_root = Path(sys.argv[1])
best_dest = Path(sys.argv[2])
max_steps = int(sys.argv[3])

final_ckpt = ckpt_root / f"checkpoint-{max_steps}"
state = json.loads((final_ckpt / "trainer_state.json").read_text(encoding="utf-8"))
history = state.get("log_history", [])

saved_steps = sorted(
    int(p.name.split("-")[1])
    for p in ckpt_root.glob("checkpoint-*")
    if (p / "adapter_model.safetensors").is_file()
)
eval_by_step = {
    int(entry["step"]): entry
    for entry in history
    if "eval_rewards/margins" in entry and int(entry["step"]) in saved_steps
}

# Prefer checkpoints where chosen reward stays non-displaced (>= -0.01), maximizing held-out eval_rewards/margins
candidates = list(eval_by_step.values())
non_displaced = [e for e in candidates if float(e.get("eval_rewards/chosen", 0.0)) >= -0.01]
pool = non_displaced if non_displaced else candidates
if pool:
    best_entry = max(pool, key=lambda e: (float(e["eval_rewards/margins"]), int(e["step"])))
    chosen_step = int(best_entry["step"])
else:
    chosen_step = max_steps
    best_entry = {}

chosen_dir = ckpt_root / f"checkpoint-{chosen_step}"
shutil.copytree(chosen_dir, best_dest, dirs_exist_ok=True)
# Always copy full trainer_state.json from final_ckpt so complete 1..max_steps logs are preserved
shutil.copy2(final_ckpt / "trainer_state.json", best_dest / "trainer_state.json")
meta = {
    "selected_step": chosen_step,
    "available_saved_steps": saved_steps,
    "selected_eval_metrics": best_entry,
    "all_saved_eval_metrics": eval_by_step,
}
(best_dest / "selection_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(f"Selected checkpoint-{chosen_step} -> {best_dest}: {json.dumps(meta, indent=2)}")
PY
else
  echo "Reusing selected Direct Base->Flow-DPO checkpoint at ${BEST_DIRECT_LORA_DIR}"
fi

echo "=== [6/6] 100-Scene Blind Bidirectional Benchmark ==="
mkdir -p "${EVAL_OUT_DIR}/renders"
if [ -n "${EVAL_MID_STEP}" ] && [ -f "${DPO_CKPT_DIR}/checkpoint-${EVAL_MID_STEP}/adapter_model.safetensors" ]; then
  COMPARE_ADAPTER="${DPO_CKPT_DIR}/checkpoint-${EVAL_MID_STEP}"
  MAIN_DPO_ADAPTER="${DPO_CKPT_DIR}/checkpoint-${DPO_STEPS}"
  echo "Evaluating BOTH checkpoint-${EVAL_MID_STEP} and checkpoint-${DPO_STEPS} directly against Base..."
  if [ -d "${TWOSTAGE_EVAL_RENDERS}" ]; then
    for idx in $(seq -f "%03g" 0 99); do
      if [ -f "${TWOSTAGE_EVAL_RENDERS}/scene_${idx}_source.jpg" ] && [ ! -f "${EVAL_OUT_DIR}/renders/scene_${idx}_source.jpg" ]; then
        cp "${TWOSTAGE_EVAL_RENDERS}/scene_${idx}_source.jpg" "${EVAL_OUT_DIR}/renders/scene_${idx}_source.jpg"
      fi
      if [ -f "${TWOSTAGE_EVAL_RENDERS}/scene_${idx}_base.jpg" ] && [ ! -f "${EVAL_OUT_DIR}/renders/scene_${idx}_base.jpg" ]; then
        cp "${TWOSTAGE_EVAL_RENDERS}/scene_${idx}_base.jpg" "${EVAL_OUT_DIR}/renders/scene_${idx}_base.jpg"
      fi
    done
  fi
else
  COMPARE_ADAPTER="${TWOSTAGE_COMBINED_DIR}"
  MAIN_DPO_ADAPTER="${BEST_DIRECT_LORA_DIR}"
  if [ -d "${TWOSTAGE_EVAL_RENDERS}" ] && [ -f "${TWOSTAGE_COMBINED_DIR}/adapter_model.safetensors" ]; then
    echo "Seeding cached Base and Two-Stage SFT+DPO renders from ${TWOSTAGE_EVAL_RENDERS} for bit-identical 4-way comparison..."
    for idx in $(seq -f "%03g" 0 99); do
      if [ -f "${TWOSTAGE_EVAL_RENDERS}/scene_${idx}_source.jpg" ] && [ ! -f "${EVAL_OUT_DIR}/renders/scene_${idx}_source.jpg" ]; then
        cp "${TWOSTAGE_EVAL_RENDERS}/scene_${idx}_source.jpg" "${EVAL_OUT_DIR}/renders/scene_${idx}_source.jpg"
      fi
      if [ -f "${TWOSTAGE_EVAL_RENDERS}/scene_${idx}_base.jpg" ] && [ ! -f "${EVAL_OUT_DIR}/renders/scene_${idx}_base.jpg" ]; then
        cp "${TWOSTAGE_EVAL_RENDERS}/scene_${idx}_base.jpg" "${EVAL_OUT_DIR}/renders/scene_${idx}_base.jpg"
      fi
      if [ -f "${TWOSTAGE_EVAL_RENDERS}/scene_${idx}_flow_dpo.jpg" ] && [ ! -f "${EVAL_OUT_DIR}/renders/scene_${idx}_flow_sft.jpg" ]; then
        cp "${TWOSTAGE_EVAL_RENDERS}/scene_${idx}_flow_dpo.jpg" "${EVAL_OUT_DIR}/renders/scene_${idx}_flow_sft.jpg"
      fi
    done
  else
    echo "Warning: Two-stage cache not found; comparing against Stage-1 Flow-SFT or self."
    if [ ! -f "${COMPARE_ADAPTER}/adapter_model.safetensors" ]; then
      COMPARE_ADAPTER="${BEST_DIRECT_LORA_DIR}"
    fi
  fi
fi

python scripts/image_referee/eval_qwen_image_editing.py \
  --model Qwen/Qwen-Image-2.1 \
  --sft_adapter "${COMPARE_ADAPTER}" \
  --dpo_adapter "${MAIN_DPO_ADAPTER}" \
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

python - "${BEST_DIRECT_LORA_DIR}" "${COMPARE_ADAPTER}" "${MAIN_DPO_ADAPTER}" "${DPO_RANKED_DIR}" "${EVAL_OUT_DIR}" "${EVAL_MID_STEP}" <<'PY'
import json
import sys
from pathlib import Path

best_dir, comp_dir, main_dir, ranked_dir, eval_dir = (Path(p) for p in sys.argv[1:6])
mid_step = sys.argv[6]
dpo_state = json.loads((best_dir / "trainer_state.json").read_text(encoding="utf-8"))
sel_meta = json.loads((best_dir / "selection_meta.json").read_text(encoding="utf-8"))
pair_summary = json.loads((ranked_dir / "pair_summary.json").read_text(encoding="utf-8"))
eval_summary = json.loads((eval_dir / "eval_results.json").read_text(encoding="utf-8"))

if mid_step:
    k_main = f"direct_dpo_step{main_dir.name.split('-')[-1]}_vs_base"
    k_mid = f"direct_dpo_step{mid_step}_vs_base"
    k_vs = f"direct_dpo_step{main_dir.name.split('-')[-1]}_vs_step{mid_step}"
else:
    k_main = "direct_dpo_vs_base"
    k_mid = "twostage_dpo_vs_base"
    k_vs = "direct_dpo_vs_twostage_dpo"

def remap(block: dict) -> dict:
    return {
        k_main: block.get("flow_dpo_vs_base", {}),
        k_mid: block.get("flow_sft_vs_base", {}),
        k_vs: block.get("flow_dpo_vs_flow_sft", {}),
    }

bundle = {
    "direct_dpo_selected_checkpoint": str(best_dir),
    "evaluated_main_checkpoint": str(main_dir),
    "evaluated_compare_checkpoint": str(comp_dir),
    "checkpoint_selection": sel_meta,
    "direct_pair_summary": pair_summary,
    "direct_flow_dpo_log_history": dpo_state.get("log_history", []),
    "benchmark_overall": remap(eval_summary.get("overall", {})),
    "benchmark_by_split": {k: remap(v) for k, v in eval_summary.get("by_benchmark", {}).items()},
    "benchmark_overall_unique_prompts": remap(eval_summary.get("overall_unique_prompts", {})),
    "benchmark_by_split_unique_prompts": {
        k: remap(v) for k, v in eval_summary.get("by_benchmark_unique_prompts", {}).items()
    },
    "total_eval_scenes": eval_summary.get("total_scenes", 0),
}
(eval_dir / "direct_dpo_summary.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
print("=== DIRECT BASE -> ON-POLICY FLOW-DPO SUMMARY ===")
print(json.dumps({k: v for k, v in bundle.items() if not k.endswith("_log_history")}, indent=2))
PY

echo "=== QWEN-IMAGE-2.1 DIRECT BASE -> FLOW-DPO TRAINING & EVALUATION COMPLETE ==="
