#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="$1"
RUN_DIR="/tmp/referee-runs/${RUN_NAME}"
OUTPUT_URI="hf://buckets/qzhang/halo-referee-runs/${REFEREE_OUTPUT}"
BASE_DIR="${RUN_DIR}/base"
SFT_DIR="${RUN_DIR}/sft"
SFT_ADAPTER="${SFT_DIR}/checkpoint-120"
MERGED_DIR="${RUN_DIR}/merged-sft"
SMPO_DIR="${RUN_DIR}/smpo"
SMPO_ADAPTER="${SMPO_DIR}/checkpoint-100"
mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/results" /workspace/scripts/image_referee/blender
cp -r /inputs/scripts/image_referee/. /workspace/scripts/image_referee/
cp -R /inputs/dataset "${RUN_DIR}/dataset"
export REFEREE_BASE_DIR="${BASE_DIR}"

python - "${RUN_DIR}" <<'PY'
import pathlib, sys, yaml
root=pathlib.Path(sys.argv[1])
for name, dataset in (("sft", "sft"), ("preference", "smpo")):
    path=pathlib.Path("/inputs/configs")/name/("sft.yaml" if name=="sft" else "smpo.yaml")
    config=yaml.safe_load(path.read_text())
    local=str(root/"dataset"/dataset)
    config["dataset"]=[local] if name=="sft" else local
    target=root/("sft.yaml" if name=="sft" else "smpo.yaml")
    target.write_text(yaml.safe_dump(config,sort_keys=False))
PY

persist() {
  python - "$RUN_DIR" "$OUTPUT_URI" <<'PY'
import sys
from huggingface_hub import HfApi
HfApi().sync_bucket(sys.argv[1], sys.argv[2], quiet=True, exclude=["base/**", "merged-sft/**", "hf-cache/**", "dataset/**"])
print("Persisted run artifacts to the private bucket", flush=True)
PY
}
trap persist EXIT

python - <<'PY'
import os
from huggingface_hub import HfApi, snapshot_download

model = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
revision = os.environ["REFEREE_MODEL_REVISION"]
path = snapshot_download(model, revision=revision, local_dir=os.environ["REFEREE_BASE_DIR"])
print(f"Pinned base model downloaded to {path}", flush=True)
PY

echo "=== Stage 1: Halo image SFT (120 steps) ==="
halo launch sft "${RUN_DIR}/sft.yaml" -n 1 -- \
  "--model_name_or_path=${BASE_DIR}" \
  "--output_dir=${SFT_DIR}" \
  --report_to=none 2>&1 | tee "${RUN_DIR}/logs/sft.log"
test -s "${SFT_ADAPTER}/adapter_model.safetensors"
python - "${SFT_ADAPTER}" "${REFEREE_MODEL_REVISION}" <<'PY'
import hashlib, json, pathlib, sys
p=pathlib.Path(sys.argv[1]); weights=p/"adapter_model.safetensors"
(p/"base_provenance.json").write_text(json.dumps({"model":"mistralai/Ministral-3-8B-Instruct-2512-BF16","model_revision":sys.argv[2],"adapter_weights_sha256":hashlib.sha256(weights.read_bytes()).hexdigest()},indent=2)+"\n")
PY
persist

echo "=== Merge the SFT LoRA for SMPO initialization ==="
python /workspace/scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "${SFT_ADAPTER}" --output_dir "${MERGED_DIR}" --dtype bf16 --quiet \
  2>&1 | tee "${RUN_DIR}/logs/merge.log"

echo "=== Stage 2: Halo image SMPO (100 preference steps) ==="
halo launch smpo "${RUN_DIR}/smpo.yaml" -n 1 -- \
  "--model_name_or_path=${MERGED_DIR}" \
  "--output_dir=${SMPO_DIR}" \
  --report_to=none 2>&1 | tee "${RUN_DIR}/logs/smpo.log"
test -s "${SMPO_ADAPTER}/adapter_model.safetensors"
python - "${SMPO_ADAPTER}" "${REFEREE_MODEL_REVISION}" "${SFT_ADAPTER}" <<'PY'
import hashlib, json, pathlib, sys
p=pathlib.Path(sys.argv[1]); weights=p/"adapter_model.safetensors"
sft=pathlib.Path(sys.argv[3])/"adapter_model.safetensors"
(p/"base_provenance.json").write_text(json.dumps({"model":"mistralai/Ministral-3-8B-Instruct-2512-BF16","model_revision":sys.argv[2],"sft_adapter_sha256":hashlib.sha256(sft.read_bytes()).hexdigest(),"merged_base":"SFT-adapted model","adapter_weights_sha256":hashlib.sha256(weights.read_bytes()).hexdigest()},indent=2)+"\n")
PY
persist

evaluate() {
  local stage="$1" repo="$2" revision="$3" model="$4" adapter="$5" label="$6"
  local args=(--dataset "${repo}" --dataset-revision "${revision}" \
    --model "${model}" --model-revision "${REFEREE_MODEL_REVISION}" \
    --output-json "${RUN_DIR}/results/${stage}-${label}.json" \
    --adapter-label "${label}")
  if [[ -n "${adapter}" ]]; then args+=(--adapter-path "${adapter}"); fi
  python -m scripts.image_referee.blender.evaluate_hub_dataset "${args[@]}" \
    2>&1 | tee "${RUN_DIR}/logs/eval-${stage}-${label}.log"
  persist
}

echo "=== Evaluate the base, SFT, and SMPO on both frozen Blender benchmarks ==="
for spec in "simple:qzhang/blender-proportion-benchmark-simple-v1:${REFEREE_SIMPLE_REVISION}" \
            "harder:qzhang/blender-proportion-benchmark-harder-v1:${REFEREE_HARDER_REVISION}"; do
  IFS=: read -r stage repo revision <<<"${spec}"
  evaluate "${stage}" "${repo}" "${revision}" "${BASE_DIR}" "" "Base"
  evaluate "${stage}" "${repo}" "${revision}" "${BASE_DIR}" "${SFT_ADAPTER}" "SFT"
  evaluate "${stage}" "${repo}" "${revision}" "${MERGED_DIR}" "${SMPO_ADAPTER}" "SMPO"
done

python - "${RUN_DIR}" <<'PY'
import json, pathlib, sys
root=pathlib.Path(sys.argv[1])
metadata=json.loads(pathlib.Path("/inputs/metadata.json").read_text())
metadata["status"]="complete"
metadata["sft_steps"]=120
metadata["smpo_steps"]=100
metadata["training_semantics"]="SFT followed by SMPO preference optimization; no online GRPO rollouts"
(root/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
print("All training and evaluation stages completed.", flush=True)
PY
persist
