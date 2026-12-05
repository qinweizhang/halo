"""Submit an isolated CPU preparation job followed by an H200 referee smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
NAMESPACE = "qzhang"
BUCKET = "qzhang/halo-referee-runs"
PREPARE_SECONDS = 1200
GPU_SECONDS = 1800


def wait_for_job(api: HfApi, job_id: str) -> None:
    last_stage = None
    while True:
        try:
            job = api.inspect_job(job_id=job_id, namespace=NAMESPACE)
        except Exception as exc:
            # A local polling interruption must not submit another paid job.
            if type(exc).__name__ not in {"ConnectError", "ReadTimeout", "RemoteProtocolError"}:
                raise
            print("Status connection interrupted; retrying the same job.", flush=True)
            time.sleep(20)
            continue
        stage = getattr(job.status.stage, "value", job.status.stage)
        if stage != last_stage:
            print("Job status:", stage, flush=True)
            last_stage = stage
        if stage in {"COMPLETED", "ERROR", "CANCELED", "DELETED"}:
            for line in api.fetch_job_logs(job_id=job_id, namespace=NAMESPACE, tail=80):
                print(line, end="" if line.endswith("\n") else "\n", flush=True)
            if stage != "COMPLETED":
                raise RuntimeError(f"Cloud job did not complete successfully: {stage}")
            return
        time.sleep(20)


def submit_stage(api: HfApi, run_name: str, stage: str, token: str, dataset_source: str = ""):
    seconds = PREPARE_SECONDS if stage == "prepare" else GPU_SECONDS
    command = [
        "bash", "-lc",
        'set -euo pipefail; mkdir -p /outputs/tmp /outputs/hf /workspace/scripts/image_referee; '
        'cp -r /inputs/referee/*.py /workspace/scripts/image_referee/; '
        'cd /workspace; exec python -c \'import sys; '
        'from scripts.image_referee.hf_stage import main; main()\' "$@"',
        "referee-stage", stage, "--run-dir", f"/outputs/runs/{run_name}",
        "--seconds", str(seconds - 30),
    ]
    job = api.run_job(
        image=IMAGE, command=command, namespace=NAMESPACE,
        flavor="cpu-basic" if stage == "prepare" else "h200",
        timeout=seconds, scheduling_timeout="20m", attempts=1,
        name=f"referee-{run_name}-{stage}",
        env={
            "PYTHONPATH": "/workspace", "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets", "TMPDIR": "/outputs/tmp",
            "HALO_DATA_ROOT": "/outputs", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "REFEREE_DATASET_SOURCE": dataset_source,
        },
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source=BUCKET, path=f"code/{run_name}", mount_path="/inputs", read_only=True),
        ],
    )
    print("Job:", job.url, flush=True)
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Upload code and submit the bounded jobs.")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/referee-hf-results"))
    parser.add_argument("--dataset-source", default="", help="Reuse an existing private bucket dataset directory.")
    args = parser.parse_args()
    print(json.dumps({
        "namespace": NAMESPACE, "private_bucket": BUCKET, "image": IMAGE,
        "cpu_prepare_timeout_seconds": PREPARE_SECONDS, "gpu_timeout_seconds": GPU_SECONDS,
        "gpu": "h200", "attempts_per_stage": 1,
        "train_rows": 64, "eval_rows": 10, "training_steps": 10,
        "dataset_source": args.dataset_source or "build from pinned source",
    }, indent=2), flush=True)
    if not args.execute:
        print("Plan only; no API calls or uploads.")
        return
    api = HfApi()
    if api.whoami().get("name") != NAMESPACE:
        raise RuntimeError("Expected the qzhang Hugging Face account")
    token = get_token()
    if not token:
        raise RuntimeError("Hugging Face authentication is missing")
    api.create_bucket(BUCKET, private=True, exist_ok=True)
    if not api.bucket_info(BUCKET).private:
        raise RuntimeError("Output bucket must be private")
    run_name = "smoke-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    with tempfile.TemporaryDirectory(prefix="referee-upload-") as temp_dir:
        staged = Path(temp_dir)
        (staged / "referee").mkdir()
        for source in (REPO_ROOT / "scripts/image_referee").glob("*.py"):
            if source.name not in {"modal_train.py", "hf_train.py"}:
                shutil.copyfile(source, staged / "referee" / source.name)
        shutil.copyfile(
            REPO_ROOT / "examples/sft/image_referee/ministral3-8b-editreward-sft-v4-vision.yaml",
            staged / "v4.yaml",
        )
        shutil.copyfile(REPO_ROOT / "experiments/evals/eval_v2_base.json", staged / "jasper-eval.json")
        hashes = {
            str(p.relative_to(staged)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in staged.rglob("*") if p.is_file()
        }
        (staged / "source_hashes.json").write_text(json.dumps(hashes, indent=2))
        api.sync_bucket(str(staged), f"hf://buckets/{BUCKET}/code/{run_name}", quiet=True)
    local_run = args.output_dir / run_name
    local_run.mkdir(parents=True, exist_ok=False)
    records = {"run_name": run_name, "bucket": BUCKET, "dataset_source": args.dataset_source, "jobs": {}}
    for stage in ("prepare", "train"):
        job = submit_stage(api, run_name, stage, token, args.dataset_source)
        records["jobs"][stage] = {"id": job.id, "url": job.url}
        (local_run / "jobs.json").write_text(json.dumps(records, indent=2))
        wait_for_job(api, job.id)
    api.download_bucket_files(
        BUCKET,
        files=[
            (f"runs/{run_name}/{name}", local_run / name)
            for name in ("metadata.json", "base.json", "trained.json", "comparison.json")
        ],
        raise_on_missing_files=True,
    )
    print((local_run / "comparison.json").read_text())
    print("Local results:", local_run)


if __name__ == "__main__":
    main()
