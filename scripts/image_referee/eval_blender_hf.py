"""Evaluate a VLM referee adapter directly on a pinned Blender HF benchmark dataset.

Matches scripts/image_referee/blender/evaluate_benchmark.py metrics exactly:
each scene is judged in both (candidate_a, candidate_b) and (candidate_b, candidate_a)
orders, reporting accuracy, both_orders_correct, order_consistency, pred_left_rate,
valid binary verdict rate, unsupported ties, and per-shape breakdown.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

from scripts.image_referee.referee import DEFAULT_MODEL, LocalVLMReferee


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VLM referee on pinned Blender HF dataset.")
    parser.add_argument("--dataset_repo", type=str, required=True)
    parser.add_argument("--revision", type=str, required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    ds = load_dataset(args.dataset_repo, split="test", revision=args.revision)
    print(f"Loaded {len(ds)} scenes from {args.dataset_repo}@{args.revision}", flush=True)

    referee = LocalVLMReferee(model_name_or_path=args.model, adapter_path=args.adapter_path)

    total = 0
    correct = 0
    parsed = 0
    valid_binary = 0
    ties = 0
    pred_left = 0
    both_ok = 0
    consistent = 0
    by_shape: dict[str, dict[str, int]] = defaultdict(lambda: {"scenes": 0, "correct": 0, "both_ok": 0})
    records = []

    for i, row in enumerate(ds, start=1):
        src = row["source_image"].convert("RGB")
        ca = row["candidate_a"].convert("RGB")
        cb = row["candidate_b"].convert("RGB")
        inst = str(row["instruction"]).strip()
        corr = str(row["correct_candidate"]).strip().lower()
        shape = str(row.get("shape") or "unknown")

        gold_orig = "left" if corr == "a" else "right"
        gold_swap = "right" if corr == "a" else "left"

        j_orig = referee.judge_pairwise(inst, src, ca, cb)
        j_swap = referee.judge_pairwise(inst, src, cb, ca)

        ok1 = j_orig.winner == gold_orig
        ok2 = j_swap.winner == gold_swap
        b_ok = ok1 and ok2
        cons = (
            j_orig.winner in ("left", "right")
            and j_swap.winner in ("left", "right")
            and j_orig.winner != j_swap.winner
        )

        for j, gold, order_name, ok in (
            (j_orig, gold_orig, "orig", ok1),
            (j_swap, gold_swap, "swapped", ok2),
        ):
            total += 1
            correct += int(ok)
            parsed += int(j.parsed)
            if j.winner in ("left", "right"):
                valid_binary += 1
                pred_left += int(j.winner == "left")
            elif j.winner == "tie":
                ties += 1
            records.append(
                {
                    "scene_id": row["scene_id"],
                    "shape": shape,
                    "order": order_name,
                    "gold_winner": gold,
                    "pred_winner": j.winner,
                    "parsed": j.parsed,
                    "correct": ok,
                    "left_score": j.left_score,
                    "right_score": j.right_score,
                    "evidence": j.evidence,
                }
            )

        both_ok += int(b_ok)
        consistent += int(cons)
        by_shape[shape]["scenes"] += 1
        by_shape[shape]["correct"] += int(ok1) + int(ok2)
        by_shape[shape]["both_ok"] += int(b_ok)

        if i % 20 == 0 or i == len(ds):
            print(
                f"[{i}/{len(ds)}] acc={correct/total:.3f} both_ok={both_ok/i:.3f} "
                f"consist={consistent/i:.3f} pred_left={pred_left/max(valid_binary,1):.3f} "
                f"valid_bin={valid_binary/total:.3f} ties={ties}",
                flush=True,
            )

    summary = {
        "dataset_repo": args.dataset_repo,
        "revision": args.revision,
        "model": args.model,
        "adapter_path": args.adapter_path,
        "scenes": len(ds),
        "judgments": total,
        "correct": correct,
        "accuracy": round(correct / max(total, 1), 4),
        "both_orders_correct": both_ok,
        "both_orders_accuracy": round(both_ok / max(len(ds), 1), 4),
        "order_consistency": round(consistent / max(len(ds), 1), 4),
        "valid_binary": valid_binary,
        "valid_binary_rate": round(valid_binary / max(total, 1), 4),
        "unsupported_ties": ties,
        "pred_left_count": pred_left,
        "pred_left_rate": round(pred_left / max(valid_binary, 1), 4),
        "parse_rate": round(parsed / max(total, 1), 4),
        "by_shape": {
            k: {
                "scenes": v["scenes"],
                "accuracy": round(v["correct"] / max(2 * v["scenes"], 1), 4),
                "both_orders_correct": v["both_ok"],
                "both_orders_accuracy": round(v["both_ok"] / max(v["scenes"], 1), 4),
            }
            for k, v in sorted(by_shape.items())
        },
        "records": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
