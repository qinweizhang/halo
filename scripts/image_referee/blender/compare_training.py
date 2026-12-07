"""Combine base/SFT/SMPO measurements into self-contained benchmark reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.image_referee.blender.report import generate_report

REPO = Path(__file__).resolve().parents[3]
DEFAULT_DATA = REPO.parent / "data"
CONDITIONS = ("Base", "SFT", "SMPO")
STAGES = {
    "simple": ("benchmark-step1-simple-100", "qzhang/blender-proportion-benchmark-simple-v1"),
    "harder": ("benchmark-step2-harder-100", "qzhang/blender-proportion-benchmark-harder-v1"),
}


def build_comparison(run_dir: Path, stage: str, dataset_root: Path) -> dict:
    job_record = json.loads((run_dir / "job.json").read_text())
    outputs = [json.loads((run_dir / "results" / f"{stage}-{name}.json").read_text()) for name in CONDITIONS]
    for output in outputs:
        if output.get("status") != "complete" or len(output.get("models", [])) != 1:
            raise ValueError(f"Incomplete result for {stage}: {output.get('dataset')}")
    metadata = job_record["metadata"]
    dataset_repo = STAGES[stage][1]
    revision = metadata["evaluation_datasets"][stage]["revision"]
    models = []
    for name, output in zip(CONDITIONS, outputs, strict=True):
        measured = output["models"][0]
        models.append({
            "label": name,
            "adapter_provenance": measured.get("adapter_provenance"),
            "records": measured["records"],
        })
    return {
        "stage": f"{stage.title()} benchmark · SFT/SMPO training run",
        "training_run": job_record["run_name"],
        "dataset": {"repo_id": dataset_repo, "revision": revision},
        "dataset_revision": revision,
        "model_revision": metadata["model_revision"],
        "job": {
            "id": job_record["job_id"],
            "url": job_record["job_url"],
            "running_seconds": job_record.get("running_seconds"),
            "cost_estimate": job_record.get("estimated_gpu_cost_usd"),
        },
        "code_commit": __import__("subprocess").run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True
        ).stdout.strip(),
        "report_generator_sha256": hashlib.sha256(Path(__file__).with_name("report.py").read_bytes()).hexdigest(),
        "comparison_notes": [
            "SFT and SMPO were trained on 300 separate Blender scenes: 270 train and 30 validation scenes.",
            "Training images were exported at 384×384 JPEG quality 80 from 512×512 CPU Cycles renders; held-out benchmark images were not resized and retain their frozen renderer.",
            "Both candidate orders are scored, but they share one scene and are not independent samples.",
            "These synthetic, renderer-shifted scenes measure this controlled proportion-preservation task only; they do not establish transfer to photographs or other editing operations.",
            "SMPO is preference optimization initialized from the SFT model; it does not use online GRPO rollouts.",
            "GPU cost is estimated from job runtime at $5/hour and excludes storage or billing adjustments.",
        ],
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=REPO / "experiments/evals")
    args = parser.parse_args()
    index = {"run_dir": str(args.run_dir), "reports": {}}
    for stage, (folder, _repo_id) in STAGES.items():
        dataset_root = args.data_root / folder
        records = [
            json.loads(line)
            for line in (dataset_root / "manifest.jsonl").read_text().splitlines()
            if line.strip()
        ]
        results = build_comparison(args.run_dir, stage, dataset_root)
        json_path = args.output_dir / f"blender-referee-sft-smpo-{stage}-results.json"
        html_path = args.output_dir / f"blender-referee-sft-smpo-{stage}.html"
        report_html = generate_report(
            results,
            records,
            dataset_root,
            f"Blender referee: Base vs SFT vs SMPO ({stage} scenes)",
        )
        if len(report_html.encode()) >= 10_000_000:
            raise ValueError(f"Self-contained report exceeds 10 MB: {html_path}")
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(results, indent=2) + "\n")
        html_path.write_text(report_html)
        summaries = {
            model["label"]: model["records"]
            for model in results["models"]
        }
        index["reports"][stage] = {
            "html": str(html_path),
            "json": str(json_path),
            "metrics": {
                name: {
                    "correct": sum(bool(row["correct"]) for row in rows),
                    "judgments": len(rows),
                    "both_orders_correct": sum(
                        all(
                            next(row for row in rows if row["scene_id"] == sid and row["order"] == order)["correct"]
                            for order in ("orig", "swapped")
                        )
                        for sid in {row["scene_id"] for row in rows}
                    ),
                    "scenes": len({row["scene_id"] for row in rows}),
                    "parsed": sum(bool(row["parsed"]) for row in rows),
                }
                for name, rows in summaries.items()
            },
        }
    index_path = args.output_dir / "blender-referee-sft-smpo-index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
