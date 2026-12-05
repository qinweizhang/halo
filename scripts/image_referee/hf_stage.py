"""Persist job artifacts explicitly rather than relying on mount write-back."""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

from scripts.image_referee import reproduction


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("stage", choices=["prepare", "train"])
    parser.add_argument("--run-dir", type=Path, required=True)
    args, _ = parser.parse_known_args()
    remote = f"hf://buckets/qzhang/halo-referee-runs/runs/{args.run_dir.name}"
    api = HfApi()
    source = os.environ.get("REFEREE_DATASET_SOURCE")
    if args.stage == "prepare" and source:
        prefix = "hf://buckets/qzhang/halo-referee-runs/"
        if not source.startswith(prefix) or not source.endswith("/dataset"):
            raise ValueError("Expected a dataset directory inside a recorded private run")
        reused = Path("/tmp/reused-dataset")
        api.sync_bucket(source, str(reused), quiet=True)
        api.download_bucket_files(
            "qzhang/halo-referee-runs",
            files=[(source.removeprefix(prefix).removesuffix("/dataset") + "/metadata.json",
                    reused / "source_metadata.json")],
            raise_on_missing_files=True,
        )
        sys.argv.extend(["--dataset-from", str(reused)])
    if args.stage == "train":
        api.sync_bucket(remote, str(args.run_dir), quiet=True)
        if not (args.run_dir / "prepared.json").is_file():
            raise FileNotFoundError("Persisted preparation marker is missing")
    try:
        reproduction.main()
    finally:
        if args.run_dir.is_dir():
            api.sync_bucket(str(args.run_dir), remote, quiet=True, exclude=["model/.cache/**"])
    print("Artifacts uploaded successfully.", flush=True)
