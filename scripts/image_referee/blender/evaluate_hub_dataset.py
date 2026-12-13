"""Evaluate a saved referee model or adapter on a pinned public Blender dataset."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scripts.image_referee.blender.evaluate_benchmark import (
    CANONICAL_MODEL,
    adapter_identity,
    build_referee,
    load_processor,
    summarize,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--adapter-label", default="Trained adapter")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()
    if args.output_json.exists():
        parser.error("Use a fresh output JSON path")

    from datasets import load_dataset  # noqa: PLC0415

    dataset = load_dataset(args.dataset, revision=args.dataset_revision, split="test", token=True)
    required = {"scene_id", "instruction", "source_image", "candidate_a", "candidate_b", "correct_candidate"}
    if not required <= set(dataset.column_names):
        raise ValueError(f"Dataset is missing required columns: {sorted(required - set(dataset.column_names))}")
    if len(dataset) != 100:
        raise ValueError(f"Expected the frozen 100-scene benchmark; found {len(dataset)} rows")

    adapter = adapter_identity(args.adapter_path, args.model, args.model_revision) if args.adapter_path else None
    result = {
        "stage": args.dataset,
        "dataset": args.dataset,
        "dataset_revision": args.dataset_revision,
        "scene_count": len(dataset),
        "model": CANONICAL_MODEL,
        "model_revision": args.model_revision,
        "status": "initializing",
        "models": [],
        "comparison_notes": [
            "Images and labels were read from the pinned evaluation-only Hub dataset.",
            "Both candidate orders for a scene are correlated observations.",
            "The training renders used CPU Cycles while the frozen benchmarks use the renderer recorded in their dataset provenance.",
        ],
    }
    write_json(args.output_json, result)
    started = time.monotonic()
    try:
        processor, result["processor"] = load_processor(args.model)
        referee = build_referee(args.model, processor, args.max_new_tokens)
        conditions = []
        if not args.adapter_path:
            conditions.append({"label": "Base", "adapter_provenance": None, "records": []})
        else:
            from peft import PeftModel  # noqa: PLC0415

            referee.model = PeftModel.from_pretrained(referee.model, str(args.adapter_path), is_trainable=False)
            referee.model.eval()
            conditions.append(
                {"label": args.adapter_label, "adapter_provenance": adapter, "records": []}
            )
        result["models"] = conditions
        result["status"] = "running"
        condition = conditions[0]
        for row_index, row in enumerate(dataset):
            winner = row["correct_candidate"]
            if winner not in ("a", "b"):
                raise ValueError(f"Invalid gold candidate at row {row_index}")
            images = {
                "source": row["source_image"].convert("RGB"),
                "a": row["candidate_a"].convert("RGB"),
                "b": row["candidate_b"].convert("RGB"),
            }
            for order in ("orig", "swapped"):
                left, right = ("a", "b") if order == "orig" else ("b", "a")
                gold = "left" if winner == left else "right"
                tick = time.monotonic()
                judgment = referee.judge_pairwise(
                    row["instruction"], images["source"], images[left], images[right]
                )
                record = {
                    "scene_id": row["scene_id"],
                    "order": order,
                    "gold_winner": gold,
                    "pred_winner": judgment.winner,
                    "parsed": judgment.parsed,
                    "correct": judgment.parsed and judgment.winner == gold,
                    "evidence": judgment.evidence,
                    "raw_text": judgment.raw_text,
                    "elapsed_seconds": round(time.monotonic() - tick, 4),
                }
                condition["records"].append(record)
                condition["summary"] = summarize(condition["records"])
                write_json(args.output_json, result)
                print(
                    f"{condition['label']} {len(condition['records'])}/{len(dataset) * 2} "
                    f"scene={row['scene_id']} order={order} correct={record['correct']} parsed={record['parsed']}",
                    flush=True,
                )
        result["status"] = "complete"
    except BaseException as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["elapsed_seconds"] = round(time.monotonic() - started, 4)
        write_json(args.output_json, result)
    print(json.dumps({"status": result["status"], "summary": result["models"][0]["summary"]}, indent=2))


if __name__ == "__main__":
    main()
