"""Evaluate a base or fine-tuned VLM referee on pairwise EditReward examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_from_disk

from scripts.image_referee.dataset import build_editreward_splits
from scripts.image_referee.referee import DEFAULT_MODEL, LocalVLMReferee


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VLM image referee on pairwise edits.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--dataset_dir", type=Path, default=None, help="Path from dataset.py save_to_disk.")
    parser.add_argument("--max_eval", type=int, default=30, help="Used when streaming directly without --dataset_dir.")
    parser.add_argument("--max_image_side", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", type=Path, default=Path("/tmp/referee_eval_results.json"))
    args = parser.parse_args()

    if args.dataset_dir is not None and args.dataset_dir.exists():
        eval_ds = load_from_disk(str(args.dataset_dir))["eval"]
    else:
        eval_ds = build_editreward_splits(
            max_train=0,
            max_eval=args.max_eval,
            max_image_side=args.max_image_side,
            seed=args.seed,
        )["eval"]

    referee = LocalVLMReferee(
        model_name_or_path=args.model,
        adapter_path=args.adapter_path,
        max_image_side=args.max_image_side,
    )

    total = len(eval_ds)
    parsed = 0
    correct = 0
    pred_left = 0
    records = []

    for idx, row in enumerate(eval_ds):
        imgs = row["images"]
        judgment = referee.judge_pairwise(
            instruction=row["instruction"],
            source_img=imgs[0],
            left_img=imgs[1],
            right_img=imgs[2],
        )
        is_correct = judgment.winner == row["winner"]
        parsed += int(judgment.parsed)
        correct += int(is_correct)
        pred_left += int(judgment.winner == "left")
        records.append(
            {
                "idx": idx,
                "source_key": row["source_key"],
                "order": row.get("order", "orig"),
                "instruction": row["instruction"],
                "gold_winner": row["winner"],
                "pred_winner": judgment.winner,
                "parsed": judgment.parsed,
                "correct": is_correct,
                "left_score": judgment.left_score,
                "right_score": judgment.right_score,
                "evidence": judgment.evidence,
                "raw_text": judgment.raw_text,
            }
        )
        print(
            f"[{idx + 1}/{total}] gold={row['winner']} pred={judgment.winner} "
            f"correct={is_correct} parsed={judgment.parsed}"
        )

    # Compute both-order consistency for consecutive (orig, swapped) symmetric eval pairs
    paired: list[tuple[bool, bool]] = []
    for i in range(0, len(records) - 1, 2):
        a, b = records[i], records[i + 1]
        if a.get("order") == "orig" and b.get("order") == "swapped" and a["source_key"] == b["source_key"]:
            paired.append((bool(a["correct"]), bool(b["correct"])))
    both_correct = sum(1 for x, y in paired if x and y)
    both_wrong = sum(1 for x, y in paired if (not x) and (not y))
    inconsistent = len(paired) - both_correct - both_wrong
    consistent_acc = (both_correct / len(paired)) if paired else None
    order_consistency = ((both_correct + both_wrong) / len(paired)) if paired else None

    summary = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "total": total,
        "parsed": parsed,
        "parse_rate": parsed / max(1, total),
        "correct": correct,
        "pairwise_accuracy": correct / max(1, total),
        "parsed_accuracy": correct / max(1, parsed),
        "pred_left_rate": pred_left / max(1, parsed),
        "consistent_pairs": len(paired),
        "consistent_both_correct": both_correct,
        "consistent_both_wrong": both_wrong,
        "inconsistent_pairs": inconsistent,
        "consistent_accuracy": consistent_acc,
        "order_consistency": order_consistency,
        "records": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cons_str = (
        f", both_ok={consistent_acc:.3f} ({both_correct}/{len(paired)}), "
        f"order_consistency={order_consistency:.3f}"
        if consistent_acc is not None
        else ""
    )
    print(
        f"\nSummary: pairwise_accuracy={summary['pairwise_accuracy']:.3f} "
        f"({correct}/{total}), parse_rate={summary['parse_rate']:.3f}, "
        f"pred_left_rate={summary['pred_left_rate']:.3f}{cons_str}"
    )


if __name__ == "__main__":
    main()
