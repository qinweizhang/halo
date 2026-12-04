"""Out-of-distribution external benchmark on public EditScore/EditReward-Bench.

Evaluates a base or LoRA-adapted VLM referee on a deterministic, task-stratified
subset of EditScore/EditReward-Bench (both (A, B) and swapped (B, A) orders),
where output_images[0] is the human-preferred edit and output_images[1] is the
dispreferred edit.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

from scripts.image_referee.referee import DEFAULT_MODEL, LocalVLMReferee


def load_stratified_scenes(num_scenes: int, max_scan: int = 1200) -> list[dict]:
    """Stream EditScore/EditReward-Bench and pick a deterministic, diverse sample across task_types."""
    stream = load_dataset("EditScore/EditReward-Bench", split="train", streaming=True)
    by_task: dict[str, list[dict]] = defaultdict(list)
    seen_keys: set[str] = set()
    scanned = 0

    for row in stream:
        scanned += 1
        out_imgs = row.get("output_images") or []
        if len(out_imgs) < 2 or row.get("input_image") is None:
            continue
        k_raw = row.get("key")
        key_id = "|".join(str(x) for x in k_raw) if isinstance(k_raw, list) else str(k_raw)
        if key_id in seen_keys:
            continue
        seen_keys.add(key_id)
        task_type = str(row.get("task_type") or "unknown")
        if len(by_task[task_type]) < 15:
            by_task[task_type].append(
                {
                    "key": key_id,
                    "instruction": str(row["instruction"]).strip(),
                    "task_type": task_type,
                    "dimension": str(row.get("dimension") or "unknown"),
                    "input_image": row["input_image"].convert("RGB"),
                    "chosen_image": out_imgs[0].convert("RGB"),
                    "rejected_image": out_imgs[1].convert("RGB"),
                }
            )
        if scanned >= max_scan and sum(len(v) for v in by_task.values()) >= num_scenes:
            break

    # Round-robin across task types so every subtask is evenly represented
    scenes: list[dict] = []
    task_names = sorted(by_task.keys())
    idx = 0
    while len(scenes) < num_scenes:
        added = False
        for t in task_names:
            if idx < len(by_task[t]):
                scenes.append(by_task[t][idx])
                added = True
                if len(scenes) >= num_scenes:
                    break
        if not added:
            break
        idx += 1
    return scenes


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VLM referee on EditScore/EditReward-Bench.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--num_scenes", type=int, default=80)
    parser.add_argument("--output_json", type=Path, default=Path("/tmp/eval_erbench.json"))
    args = parser.parse_args()

    scenes = load_stratified_scenes(args.num_scenes)
    print(f"Loaded {len(scenes)} stratified EditReward-Bench scenes across {len({s['task_type'] for s in scenes})} task types.")

    referee = LocalVLMReferee(model_name_or_path=args.model, adapter_path=args.adapter_path)

    total = 0
    correct = 0
    parsed = 0
    pred_left = 0
    both_ok = 0
    consistent = 0
    by_dim: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "both_ok": 0, "acc_ok": 0})
    by_task: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "both_ok": 0, "acc_ok": 0})
    records = []

    for i, s in enumerate(scenes, start=1):
        j_orig = referee.judge_pairwise(s["instruction"], s["input_image"], s["chosen_image"], s["rejected_image"])
        j_swap = referee.judge_pairwise(s["instruction"], s["input_image"], s["rejected_image"], s["chosen_image"])

        ok1 = j_orig.winner == "left"
        ok2 = j_swap.winner == "right"
        b_ok = ok1 and ok2
        cons = b_ok or ((not ok1) and (not ok2))

        total += 2
        correct += int(ok1) + int(ok2)
        parsed += int(j_orig.parsed) + int(j_swap.parsed)
        pred_left += int(j_orig.winner == "left") + int(j_swap.winner == "left")
        both_ok += int(b_ok)
        consistent += int(cons)

        for bucket_map, bkey in ((by_dim, s["dimension"]), (by_task, s["task_type"])):
            bucket_map[bkey]["n"] += 1
            bucket_map[bkey]["both_ok"] += int(b_ok)
            bucket_map[bkey]["acc_ok"] += int(ok1) + int(ok2)

        records.append(
            {
                "scene_idx": i - 1,
                "key": s["key"],
                "task_type": s["task_type"],
                "dimension": s["dimension"],
                "instruction": s["instruction"],
                "orig_pred": j_orig.winner,
                "orig_ok": ok1,
                "orig_scores": [j_orig.left_score, j_orig.right_score],
                "orig_evidence": j_orig.evidence,
                "swap_pred": j_swap.winner,
                "swap_ok": ok2,
                "both_ok": b_ok,
            }
        )
        if i % 10 == 0 or i == len(scenes):
            print(
                f"[{i}/{len(scenes)}] acc={correct/total:.3f} both_ok={both_ok/i:.3f} "
                f"consist={consistent/i:.3f} pred_left={pred_left/total:.3f} parse={parsed/total:.3f}",
                flush=True,
            )

    summary = {
        "benchmark": "EditScore/EditReward-Bench",
        "model": args.model,
        "adapter_path": args.adapter_path,
        "scenes": len(scenes),
        "total_pairs": total,
        "pairwise_accuracy": round(correct / max(total, 1), 4),
        "both_ok": round(both_ok / max(len(scenes), 1), 4),
        "order_consistency": round(consistent / max(len(scenes), 1), 4),
        "pred_left_rate": round(pred_left / max(total, 1), 4),
        "parse_rate": round(parsed / max(total, 1), 4),
        "by_dimension": {
            k: {
                "scenes": v["n"],
                "both_ok": round(v["both_ok"] / max(v["n"], 1), 4),
                "pairwise_accuracy": round(v["acc_ok"] / max(2 * v["n"], 1), 4),
            }
            for k, v in sorted(by_dim.items())
        },
        "by_task_type": {
            k: {
                "scenes": v["n"],
                "both_ok": round(v["both_ok"] / max(v["n"], 1), 4),
                "pairwise_accuracy": round(v["acc_ok"] / max(2 * v["n"], 1), 4),
            }
            for k, v in sorted(by_task.items())
        },
        "records": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
