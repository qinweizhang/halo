"""Run bounded Blender-image SFT and SMPO on the user's Hugging Face H200."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

REPO = Path(__file__).resolve().parents[3]
TRAIN_DATASET = REPO.parent / "data/blender-referee-training-v1-hf-384"
NAMESPACE = "qzhang"
BUCKET = "qzhang/halo-referee-runs"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
GPU_SECONDS = 7200  # At the last checked H200 rate ($5/hour), at most $10 compute.
DATASETS = {
    "simple": ("qzhang/blender-proportion-benchmark-simple-v1", "8ac55bb603123a5dd7894fc047ae8d1ec9cfd69b"),
    "harder": ("qzhang/blender-proportion-benchmark-harder-v1", "9ba6708af018b26edc2f4925bbda7d6d96b821cd"),
}


def wait_for_job(api: HfApi, job_id: str) -> object:
    last_stage = None
    while True:
        try:
            job = api.inspect_job(job_id=job_id, namespace=NAMESPACE)
        except Exception as exc:
            if type(exc).__name__ not in {"ConnectError", "ReadTimeout", "RemoteProtocolError"}:
                raise
            print("Connection interrupted; checking the same job again (no retry submission).", flush=True)
            time.sleep(20)
            continue
        stage = getattr(job.status.stage, "value", job.status.stage)
        if stage != last_stage:
            print("Job status:", stage, flush=True)
            last_stage = stage
        if stage in {"COMPLETED", "ERROR", "CANCELED", "DELETED"}:
            for line in api.fetch_job_logs(job_id=job_id, namespace=NAMESPACE, tail=100):
                print(line, end="" if line.endswith("\n") else "\n", flush=True)
            if stage != "COMPLETED":
                raise RuntimeError(f"Training/evaluation job ended as {stage}; inspect its persisted logs.")
            return job
        time.sleep(20)


def stage_inputs(stage: Path, model_revision: str, dataset_revisions: dict[str, str]) -> dict:
    configs = stage / "configs"
    code = stage / "scripts/image_referee"
    (configs / "sft").mkdir(parents=True)
    (configs / "preference").mkdir(parents=True)
    (code / "blender").mkdir(parents=True)
    for rel in (
        "scripts/image_referee/__init__.py",
        "scripts/image_referee/referee.py",
        "scripts/image_referee/rewards.py",
        "scripts/image_referee/blender/__init__.py",
        "scripts/image_referee/blender/evaluate_benchmark.py",
        "scripts/image_referee/blender/evaluate_hub_dataset.py",
    ):
        shutil.copyfile(REPO / rel, stage / rel)
    shutil.copyfile(
        REPO / "examples/sft/image_referee/ministral3-8b-blender-sft-v1.yaml",
        configs / "sft/sft.yaml",
    )
    shutil.copyfile(
        REPO / "examples/preference/image_referee/smpo-ministral3-8b-blender-v1.yaml",
        configs / "preference/smpo.yaml",
    )
    shutil.copyfile(REPO / "scripts/image_referee/blender/hf_train_job.sh", stage / "run.sh")
    summary = json.loads((TRAIN_DATASET / "summary.json").read_text())
    if summary["scenes"] != 300 or summary["rows"] != {"train": 540, "test": 60}:
        raise ValueError("Unexpected Blender training-set sizes")
    shutil.copytree(TRAIN_DATASET, stage / "dataset")
    training_hashes = {
        str(path.relative_to(stage / "dataset")): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (stage / "dataset").rglob("*") if path.is_file()
    }
    training_digest = hashlib.sha256(
        json.dumps(training_hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    metadata = {
        "run_type": "blender-sft-smpo",
        "model": MODEL,
        "model_revision": model_revision,
        "training_dataset": summary,
        "training_dataset_repo_upload": "not required; the validated local DatasetDict is staged privately in the artifact bucket",
        "training_dataset_files_sha256": training_hashes,
        "training_dataset_digest": training_digest,
        "evaluation_datasets": {
            "simple": {"repo_id": DATASETS["simple"][0], "revision": DATASETS["simple"][1]},
            "harder": {"repo_id": DATASETS["harder"][0], "revision": DATASETS["harder"][1]},
        },
        "gpu_timeout_seconds": GPU_SECONDS,
        "retries": 0,
    }
    (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    hashes = {
        str(path.relative_to(stage)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in stage.rglob("*") if path.is_file()
    }
    (stage / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Upload the plan and submit the H200 job.")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/referee-blender-results"))
    args = parser.parse_args()
    print(json.dumps({
        "account": NAMESPACE,
        "model": MODEL,
        "training_dataset": "300-scene validated local DatasetDict staged to the private halo-referee-runs bucket",
        "stages": ["120-step SFT", "merge SFT adapter", "100-step SMPO", "base/SFT/SMPO evaluation on 2 frozen 100-scene sets"],
        "gpu": "H200",
        "timeout_seconds": GPU_SECONDS,
        "max_estimated_gpu_cost_usd": GPU_SECONDS * 5 / 3600,
        "attempts": 1,
        "publishes_model_or_dataset": False,
    }, indent=2), flush=True)
    if not args.execute:
        print("Plan only; no job submitted.")
        return

    api = HfApi()
    if api.whoami().get("name") != NAMESPACE or not api.bucket_info(BUCKET).private:
        raise RuntimeError("Expected the qzhang account and its private artifact bucket")
    token = get_token()
    if not token:
        raise RuntimeError("Hugging Face authentication is required")
    eval_revisions = {key: api.dataset_info(repo).sha for key, (repo, _) in DATASETS.items()}
    model_revision = api.model_info(MODEL).sha
    run_name = "blender-" + datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    local_output = args.output_dir / run_name
    local_output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="blender-hf-job-") as temp:
        staged = Path(temp)
        metadata = stage_inputs(
            staged,
            model_revision,
            eval_revisions,
        )
        api.sync_bucket(str(staged), f"hf://buckets/{BUCKET}/code/{run_name}")
    remote_output = f"runs/{run_name}"
    job = api.run_job(
        image=IMAGE,
        command=["bash", "/inputs/run.sh", run_name],
        namespace=NAMESPACE,
        flavor="h200",
        timeout=GPU_SECONDS,
        scheduling_timeout="20m",
        attempts=1,
        name=f"referee-{run_name}",
        env={
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
            "TMPDIR": "/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "REFEREE_RUN_NAME": run_name,
            "REFEREE_OUTPUT": remote_output,
            "REFEREE_DATASET_SHA256": metadata["training_dataset_digest"],
            "REFEREE_MODEL_REVISION": model_revision,
            "REFEREE_SIMPLE_REVISION": eval_revisions["simple"],
            "REFEREE_HARDER_REVISION": eval_revisions["harder"],
        },
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source=BUCKET, path=f"code/{run_name}", mount_path="/inputs", read_only=True),
        ],
    )
    print(f"Job: {job.url}", flush=True)
    record = {"run_name": run_name, "job_id": job.id, "job_url": job.url, "metadata": metadata}
    (local_output / "job.json").write_text(json.dumps(record, indent=2) + "\n")
    finished = wait_for_job(api, job.id)
    api.sync_bucket(
        f"hf://buckets/{BUCKET}/{remote_output}", str(local_output), quiet=True,
    )
    record["running_seconds"] = finished.durations.running_secs
    record["estimated_gpu_cost_usd"] = finished.durations.running_secs * 5 / 3600
    (local_output / "job.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Downloaded artifacts:", local_output, flush=True)


if __name__ == "__main__":
    main()
