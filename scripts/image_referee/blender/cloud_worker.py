"""Run one bounded evaluation stage in the Halo image and persist its results."""

import argparse
import json
import signal
import subprocess
import time
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    deadline = time.monotonic() + args.seconds
    output = Path("/tmp/benchmark-results")
    output.mkdir()
    metadata = json.loads(Path("/inputs/metadata.json").read_text())
    model_path = "/model"
    adapter_path = "/inputs/adapter"
    if not args.preflight:
        # Safetensors mmap on a FUSE model mount can deadlock. Materialize files
        # on local disk before Transformers or PEFT opens tensor storages.
        api = HfApi()
        model_path = "/tmp/model-local"
        adapter_path = "/tmp/adapter-local"
        print("Materializing model and adapter on local disk before inference", flush=True)
        api.sync_bucket(
            "hf://buckets/qzhang/halo-referee-runs/runs/smoke-20261205-162440/model",
            model_path,
            quiet=True,
            exclude=[".cache/**"],
        )
        api.sync_bucket(
            f"hf://buckets/qzhang/halo-referee-runs/benchmark-inputs/{args.run_name}/adapter",
            adapter_path,
            quiet=True,
        )
    result_name = "preflight.json" if args.preflight else "evaluation.json"
    command = [
        "python",
        "-m",
        "scripts.image_referee.blender.evaluate_benchmark",
        "--manifest",
        "/inputs/data/manifest.jsonl",
        "--image-root",
        "/inputs/data",
        "--model",
        model_path,
        "--model-revision",
        metadata["model_revision"],
        "--adapter-path",
        adapter_path,
        "--adapter-label",
        "10-step smoke adapter (pipeline control)",
        "--output-json",
        str(output / result_name),
        "--stage",
        args.stage,
    ]
    if args.preflight:
        command.append("--preflight-only")
    remaining = deadline - time.monotonic() - 60
    if remaining <= 0:
        raise TimeoutError("Model staging exhausted the allotted execution time")
    process = subprocess.Popen(command)
    try:
        try:
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise TimeoutError("Evaluation reached its bounded deadline") from None
        if code:
            raise RuntimeError(f"Evaluation exited with status {code}")
    finally:
        HfApi().sync_bucket(
            str(output), f"hf://buckets/qzhang/halo-referee-runs/benchmarks/{args.run_name}", quiet=True
        )
    print("Evaluation artifacts uploaded.", flush=True)


if __name__ == "__main__":
    main()
