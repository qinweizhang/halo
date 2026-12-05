"""Run the referee smoke pipeline on Modal using an isolated persistent Volume."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import modal

from scripts.image_referee.reproduction import prepare_run, train_run

REPO_ROOT = Path(__file__).resolve().parents[2]
VOLUME_NAME = "qzhang-image-referee-runs"
GPU_SECONDS = 900
PREPARE_SECONDS = 900

app = modal.App("qzhang-image-referee-smoke")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace", "HF_HOME": "/outputs/hf",
        "HF_DATASETS_CACHE": "/outputs/hf/datasets", "TMPDIR": "/outputs/tmp",
        "HALO_DATA_ROOT": "/outputs", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(
        REPO_ROOT / "scripts/image_referee", "/workspace/scripts/image_referee",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_file(
        REPO_ROOT / "examples/sft/image_referee/ministral3-8b-editreward-sft-v4-vision.yaml",
        "/inputs/v4.yaml",
    )
    .add_local_file(REPO_ROOT / "experiments/evals/eval_v2_base.json", "/inputs/jasper-eval.json")
)
hf_secret = modal.Secret.from_name("qzhang-huggingface", required_keys=["HF_TOKEN"])


def create_cache_directories() -> None:
    for subdir in ("tmp", "hf", "runs"):
        (Path("/outputs") / subdir).mkdir(parents=True, exist_ok=True)


@app.function(
    image=image, cpu=(2, 2), memory=(8192, 8192), volumes={"/outputs": volume},
    secrets=[hf_secret], timeout=PREPARE_SECONDS, retries=0, max_containers=1, scaledown_window=2,
)
def prepare(run_name: str) -> dict:
    create_cache_directories()
    try:
        return prepare_run(
            Path("/outputs/runs") / run_name, Path("/inputs/v4.yaml"),
            Path("/inputs/jasper-eval.json"), PREPARE_SECONDS,
        )
    finally:
        volume.commit()


@app.function(
    image=image, gpu="H200", cpu=(4, 4), memory=(32768, 32768), volumes={"/outputs": volume},
    secrets=[hf_secret], timeout=GPU_SECONDS, retries=0, max_containers=1, scaledown_window=2,
)
def smoke(run_name: str) -> dict:
    volume.reload()
    create_cache_directories()
    try:
        return train_run(Path("/outputs/runs") / run_name, GPU_SECONDS)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(execute: bool = False) -> None:
    print(json.dumps({
        "stage": "smoke", "gpu": "H200", "volume": VOLUME_NAME, "secret": "qzhang-huggingface",
        "train_rows": 64, "eval_rows": 10, "training_steps": 10,
        "cpu_prepare_timeout_seconds": PREPARE_SECONDS, "gpu_timeout_seconds": GPU_SECONDS,
        "retries": 0, "publishes_models": False,
    }, indent=2))
    if not execute:
        print("Plan only. No remote function has been called. Use --execute after authenticating and checking credits.")
        return
    run_name = "smoke-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    print("Persistent run:", run_name)
    prepare.remote(run_name)
    print(json.dumps(smoke.remote(run_name), indent=2))
