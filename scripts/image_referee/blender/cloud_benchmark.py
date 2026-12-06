"""Submit preflight and evaluation-only Jobs with a strict per-stage GPU timeout."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

from scripts.image_referee.blender.benchmark import validate_benchmark
from scripts.image_referee.blender.generate import file_hash

REPO = Path(__file__).resolve().parents[3]
BUCKET = "qzhang/halo-referee-runs"
TRAIN_RUN = "runs/smoke-20261205-162440"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def wait(api: HfApi, job_id: str) -> object:
    last_stage = None
    while True:
        try:
            job = api.inspect_job(job_id=job_id, namespace="qzhang")
        except Exception as exc:
            if type(exc).__name__ not in {"ConnectError", "ReadTimeout", "RemoteProtocolError"}:
                raise
            print("Reconnecting to the same job; no new job submitted", flush=True)
            time.sleep(20)
            continue
        stage = getattr(job.status.stage, "value", job.status.stage)
        if stage != last_stage:
            print(job_id, stage, flush=True)
            last_stage = stage
        if stage in {"COMPLETED", "ERROR", "CANCELED", "DELETED"}:
            for line in api.fetch_job_logs(job_id=job_id, namespace="qzhang", tail=12):
                print(line[-1500:], flush=True)
            return job
        time.sleep(20)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-repo", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--adapter-inputs", help="Reuse an owned benchmark-inputs/.../adapter bucket prefix")
    parser.add_argument("--expected-adapter-sha256", help="Pinned weight hash required when reusing an adapter")
    parser.add_argument(
        "--gpu-seconds", type=int, default=2400, help="Remaining GPU allowance; never exceeds 40 minutes"
    )
    args = parser.parse_args()
    if not 120 <= args.gpu_seconds <= 2400:
        parser.error("GPU allowance must be between 120 and 2400 seconds")
    if args.adapter_inputs and (
        not args.adapter_inputs.startswith("benchmark-inputs/")
        or not args.adapter_inputs.endswith("/adapter")
        or not args.expected_adapter_sha256
    ):
        parser.error("Adapter reuse requires an owned benchmark prefix and pinned weight hash")
    records, config = validate_benchmark(args.source.resolve())
    if len(records) != 100 or any(r["split"] != "test" for r in records):
        raise ValueError("Expected exactly 100 evaluation-only scenes")
    print("Plan: CPU preflight (5 min), then one H200 (40 min maximum), no training", flush=True)
    if not args.execute:
        return
    api = HfApi()
    if api.whoami()["name"] != "qzhang" or not api.bucket_info(BUCKET).private:
        raise ValueError("Expected qzhang and its private artifact bucket")
    if args.output.exists():
        raise FileExistsError("Use a fresh local result directory")
    args.output.mkdir(parents=True)
    run_name = f"{config['stage']}-" + datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    with tempfile.TemporaryDirectory(prefix="benchmark-inputs-") as temporary:
        staged = Path(temporary)
        shutil.copytree(REPO / "scripts/image_referee", staged / "code", ignore=shutil.ignore_patterns("__pycache__"))
        data = staged / "data"
        data.mkdir()
        for name in ("manifest.jsonl", "config.json"):
            shutil.copyfile(args.source / name, data / name)
        for r in records:
            for relative in (r["source"], *r["candidates"].values(), f"scenes/{r['scene_id']}/metadata.json"):
                destination = data / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(args.source / relative, destination)
        adapter = staged / "adapter"
        adapter.mkdir()
        files = [(f"{TRAIN_RUN}/metadata.json", staged / "metadata.json")]
        if not args.adapter_inputs:
            files.extend(
                (f"{TRAIN_RUN}/checkpoints/checkpoint-10/{name}", adapter / name)
                for name in ("adapter_config.json", "adapter_model.safetensors")
            )
        api.download_bucket_files(
            BUCKET,
            files=files,
            raise_on_missing_files=True,
        )
        metadata = json.loads((staged / "metadata.json").read_text())
        (adapter / "base_provenance.json").write_text(
            json.dumps(
                {
                    "model": metadata["model"],
                    "model_revision": metadata["model_revision"],
                    "training_bucket": BUCKET,
                    "training_run": TRAIN_RUN,
                    "scope": "10-step smoke adapter; not Jasper's full SFT model",
                },
                indent=2,
            )
        )
        metadata.update(
            {
                "dataset_repo": args.dataset_repo,
                "dataset_revision": args.dataset_revision,
                "manifest_sha256": file_hash(data / "manifest.jsonl"),
                "stage": config["stage"],
                "adapter_bucket_path": args.adapter_inputs or f"benchmark-inputs/{run_name}/adapter",
                "expected_adapter_sha256": args.expected_adapter_sha256,
            }
        )
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2))
        (staged / "code_hashes.json").write_text(
            json.dumps(
                {str(p.relative_to(staged / "code")): file_hash(p) for p in (staged / "code").rglob("*.py")}, indent=2
            )
        )
        api.sync_bucket(str(staged), f"hf://buckets/{BUCKET}/benchmark-inputs/{run_name}", quiet=True)
    receipt = {
        "run_name": run_name,
        "dataset": {"repo_id": args.dataset_repo, "revision": args.dataset_revision, "scenes": 100},
        "jobs": {},
        "gpu_timeout_seconds": args.gpu_seconds,
    }
    for preflight in (True, False):
        seconds = 300 if preflight else args.gpu_seconds
        bootstrap = (
            "set -euo pipefail; mkdir -p /workspace/scripts/image_referee; "
            "cp -r /inputs/code/. /workspace/scripts/image_referee/; cd /workspace; "
            'exec python -m scripts.image_referee.blender.cloud_worker "$@"'
        )
        command = [
            "bash",
            "-lc",
            bootstrap,
            "benchmark-stage",
            "--stage",
            config["stage"],
            "--run-name",
            run_name,
            "--seconds",
            str(seconds),
        ] + (["--preflight"] if preflight else [])
        job = api.run_job(
            image=IMAGE,
            command=command,
            namespace="qzhang",
            flavor="cpu-basic" if preflight else "h200",
            timeout=seconds,
            scheduling_timeout="20m",
            attempts=1,
            name=f"benchmark-{run_name}-{'preflight' if preflight else 'eval'}",
            env={"PYTHONPATH": "/workspace", "HF_HOME": "/tmp/hf", "PYTHONUNBUFFERED": "1"},
            secrets={"HF_TOKEN": get_token()},
            volumes=[
                Volume(
                    type="bucket",
                    source=BUCKET,
                    path=f"benchmark-inputs/{run_name}",
                    mount_path="/inputs",
                    read_only=True,
                ),
                Volume(type="bucket", source=BUCKET, path=f"{TRAIN_RUN}/model", mount_path="/model", read_only=True),
                Volume(
                    type="bucket",
                    source=BUCKET,
                    path=metadata["adapter_bucket_path"],
                    mount_path="/adapter",
                    read_only=True,
                ),
            ],
        )
        kind = "preflight" if preflight else "evaluation"
        receipt["jobs"][kind] = {"id": job.id, "url": job.url}
        (args.output / "jobs.json").write_text(json.dumps(receipt, indent=2))
        print("Job:", job.url, flush=True)
        finished = wait(api, job.id)
        name = "preflight.json" if preflight else "evaluation.json"
        api.download_bucket_files(
            BUCKET, files=[(f"benchmarks/{run_name}/{name}", args.output / name)], raise_on_missing_files=True
        )
        if getattr(finished.status.stage, "value", finished.status.stage) != "COMPLETED":
            raise RuntimeError(f"{kind} failed; no automatic paid retry")
        if preflight and args.expected_adapter_sha256:
            preflight_result = json.loads((args.output / name).read_text())
            if preflight_result["adapter_preflight"]["adapter_weights_sha256"] != args.expected_adapter_sha256:
                raise ValueError("Reused adapter hash differs; refusing GPU submission")
        if not preflight:
            results = json.loads((args.output / name).read_text())
            results["dataset"] = receipt["dataset"]
            results["job"] = {
                **receipt["jobs"][kind],
                "running_seconds": finished.durations.running_secs,
                "cost_estimate": finished.durations.running_secs * 5 / 3600,
            }
            results["comparison_notes"].extend(
                [
                    "Jasper's full SFT adapter is unavailable to this account; the saved 10-step adapter is only a pipeline control.",
                    "These newly generated benchmark scenes were not used for project fine-tuning; the base model's pretraining data is not audited here.",
                ]
            )
            (args.output / name).write_text(json.dumps(results, indent=2))
    print("Saved results:", args.output, flush=True)


if __name__ == "__main__":
    main()
