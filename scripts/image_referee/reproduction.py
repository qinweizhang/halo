"""Prepare and execute the referee smoke pipeline inside the Halo image."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DATASET = "TIGER-Lab/EditReward-Data"


def run_command(command: list[str], log: Path, deadline: float) -> None:
    """Run within the remaining time budget and retain subprocess output."""
    remaining = int(deadline - time.monotonic())
    if remaining <= 0:
        raise TimeoutError("Run time budget exhausted; no further commands were started")
    print("Running:", " ".join(command), flush=True)
    with log.open("w") as output:
        try:
            subprocess.run(
                command, cwd="/workspace", stdout=output, stderr=subprocess.STDOUT,
                timeout=remaining, check=True,
            )
        finally:
            output.flush()
            print(log.read_text()[-6000:], flush=True)


def verify_eval_manifest(actual: list[dict], expected: list[dict]) -> None:
    """Raise when rebuilt evaluation metadata differs from the frozen reference."""
    fields = ("source_key", "order", "instruction", "gold_winner")
    if len(actual) != 10 or len(expected) != 10 or any(
        {k: a[k] for k in fields} != {k: b[k] for k in fields}
        for a, b in zip(actual, expected, strict=True)
    ):
        raise ValueError("Rebuilt eval metadata differs from Jasper's frozen examples; review before training")


def prepare_run(run_dir: Path, recipe: Path, reference: Path, seconds: int, dataset_from: Path | None = None) -> dict:
    """Create an isolated pinned dataset and v4-derived ten-step recipe."""
    run_dir.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + seconds - 30
    api = HfApi()
    metadata = {
        "model": MODEL, "model_revision": api.model_info(MODEL).sha,
        "dataset": DATASET, "dataset_revision": api.dataset_info(DATASET).sha,
        "stage": "smoke", "seed": 42, "train_rows": 64, "eval_rows": 10,
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    if dataset_from is not None:
        from datasets import load_from_disk  # noqa: PLC0415

        provenance = json.loads((dataset_from / "source_metadata.json").read_text())
        for field in ("dataset", "dataset_revision", "seed", "train_rows", "eval_rows"):
            if provenance[field] != metadata[field]:
                raise ValueError(f"Reused dataset provenance differs: {field}")
        metadata["reused_dataset_provenance"] = provenance
        dataset = load_from_disk(str(dataset_from))
        if len(dataset["train"]) != 64 or len(dataset["eval"]) != 10:
            raise ValueError("Reused smoke dataset has unexpected split sizes")
        for split in dataset.values():
            for row in split:
                for image in row["images"]:
                    image.load()
        shutil.copytree(dataset_from, run_dir / "dataset")
    else:
        run_command([
            "python", "-m", "scripts.image_referee.dataset",
            "--output_dir", str(run_dir / "dataset"), "--max_train", "64", "--max_eval", "10",
            "--min_margin_train", "2.0", "--min_margin_eval", "1.0", "--seed", "42",
            "--revision", metadata["dataset_revision"],
        ], run_dir / "prepare.log", deadline)
    actual = json.loads((run_dir / "dataset/eval_manifest.json").read_text())
    expected = json.loads(reference.read_text())["records"][:10]
    verify_eval_manifest(actual, expected)
    model_path = snapshot_download(
        MODEL, revision=metadata["model_revision"],
        local_dir=run_dir / "model",
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja", "*.txt", "*.tiktoken"],
    )
    config = yaml.safe_load(recipe.read_text())
    config.update({
        "model_name_or_path": model_path, "dataset": [str(run_dir / "dataset/train")],
        "output_dir": str(run_dir / "checkpoints"), "max_steps": 10, "warmup_steps": 1,
        "save_steps": 10, "eval_strategy": "no", "report_to": "none",
        "dataset_num_proc": 1, "test_size": 0.05,
    })
    (run_dir / "smoke.yaml").write_text(yaml.safe_dump(config))
    metadata.update({"model_path": model_path, "eval_metadata_matches_jasper_prefix": True})
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (run_dir / "prepared.json").write_text(json.dumps({"complete": True}))
    return metadata


def train_run(run_dir: Path, seconds: int) -> dict:
    """Evaluate, train ten Halo steps, and evaluate the saved adapter."""
    if not (run_dir / "prepared.json").is_file():
        raise FileNotFoundError("Preparation did not finish; refusing to train")
    metadata = json.loads((run_dir / "metadata.json").read_text())
    dataset_dir = run_dir / "dataset"
    if not (dataset_dir / "dataset_dict.json").is_file():
        raise FileNotFoundError("Prepared dataset is missing; refusing the evaluator's fallback")
    deadline = time.monotonic() + seconds - 30
    common = ["--model", metadata["model_path"], "--dataset_dir", str(dataset_dir)]
    run_command([
        "python", "-m", "scripts.image_referee.evaluate", *common,
        "--output_json", str(run_dir / "base.json"),
    ], run_dir / "base.log", deadline)
    run_command([
        "halo", "launch", "sft", str(run_dir / "smoke.yaml"), "-n", "1", "--", "--report_to=none",
    ], run_dir / "training.log", deadline)
    adapter = run_dir / "checkpoints/checkpoint-10"
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError("Halo did not save the expected LoRA adapter")
    run_command([
        "python", "-m", "scripts.image_referee.evaluate", *common,
        "--adapter_path", str(adapter), "--output_json", str(run_dir / "trained.json"),
    ], run_dir / "trained.log", deadline)
    result = {
        label: {
            k: v for k, v in json.loads((run_dir / f"{label}.json").read_text()).items()
            if k != "records"
        }
        for label in ("base", "trained")
    }
    (run_dir / "comparison.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train"])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, default=Path("/inputs/v4.yaml"))
    parser.add_argument("--reference", type=Path, default=Path("/inputs/jasper-eval.json"))
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--dataset-from", type=Path, default=None)
    args = parser.parse_args()
    if args.seconds < 60:
        parser.error("--seconds must leave at least sixty seconds for a stage")
    result = (
        prepare_run(args.run_dir, args.recipe, args.reference, args.seconds, args.dataset_from)
        if args.stage == "prepare" else train_run(args.run_dir, args.seconds)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
