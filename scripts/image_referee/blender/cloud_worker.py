"""Run one bounded evaluation stage in the Halo image and persist its results."""

import argparse
import json
import signal
import subprocess
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    output = Path("/tmp/benchmark-results")
    output.mkdir()
    metadata = json.loads(Path("/inputs/metadata.json").read_text())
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
        "/model",
        "--model-revision",
        metadata["model_revision"],
        "--adapter-path",
        "/inputs/adapter",
        "--adapter-label",
        "10-step smoke adapter (pipeline control)",
        "--output-json",
        str(output / result_name),
        "--stage",
        args.stage,
    ]
    if args.preflight:
        command.append("--preflight-only")
    process = subprocess.Popen(command)
    try:
        try:
            code = process.wait(timeout=args.seconds - 60)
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
