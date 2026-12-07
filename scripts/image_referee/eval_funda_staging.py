"""Evaluate Base vs Finetuned VLM Referee on real-world Funda virtual home-staging rooms.

Tests 12 real rooms from out/funda_huisvijverlaan_15/manifest.json across:
  1. Style adherence (Japandi vs Hotelchic — objective ground truth: japandi)
  2. Style adherence (Industrial vs Landelijk — objective ground truth: industrieel)
  3. Open architectural-preservation reranking (Scandinavisch vs Mediterraans — order consistency)
Every pair is evaluated in both (A, B) and swapped (B, A) orders.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from scripts.image_referee.referee import DEFAULT_MODEL, LocalVLMReferee

TASKS = [
    (
        "japandi_vs_hotelchic",
        "Virtually restyle this room in Japandi interior style (minimalist Japanese-Scandinavian warmth, light wood, calm neutral palette) while strictly preserving the room's walls, windows, ceiling, layout, and architectural proportions.",
        "japandi",
        "hotelchic",
        "left",  # gold in orig order
    ),
    (
        "industrieel_vs_landelijk",
        "Virtually restyle this room in Industrial (Industrieel) interior style (dark metal accents, raw textures, urban loft aesthetic) while strictly preserving the room's walls, windows, ceiling, layout, and architectural proportions.",
        "industrieel",
        "landelijk",
        "left",  # gold in orig order
    ),
    (
        "scandinavisch_vs_mediterraans",
        "Virtually restyle this room into a clean, cohesive modern interior while strictly preserving all walls, windows, doors, ceiling, and room proportions.",
        "scandinavisch",
        "mediterraans",
        None,  # open quality comparison — measure order consistency + reasoning
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VLM referee on Funda virtual staging pairs.")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    rooms = manifest["rooms"]
    referee = LocalVLMReferee(model_name_or_path=args.model, adapter_path=args.adapter_path)

    records = []
    obj_total = obj_correct = obj_both_ok = obj_scenes = 0
    all_cons = all_scenes = all_left = all_valid = 0

    for room in rooms:
        rnum = room["room"]
        rdir = args.data_dir / f"room_{rnum:02d}"
        orig_img = Image.open(rdir / "original_roomvo.jpg").convert("RGB")

        for task_id, inst, style_a, style_b, gold_orig in TASKS:
            img_a = Image.open(rdir / f"{style_a}.jpg").convert("RGB")
            img_b = Image.open(rdir / f"{style_b}.jpg").convert("RGB")

            j_orig = referee.judge_pairwise(inst, orig_img, img_a, img_b)
            j_swap = referee.judge_pairwise(inst, orig_img, img_b, img_a)

            cons = (
                j_orig.winner in ("left", "right")
                and j_swap.winner in ("left", "right")
                and j_orig.winner != j_swap.winner
            )
            all_scenes += 1
            all_cons += int(cons)
            for j in (j_orig, j_swap):
                if j.winner in ("left", "right"):
                    all_valid += 1
                    all_left += int(j.winner == "left")

            ok1 = ok2 = both_ok = None
            if gold_orig is not None:
                gold_swap = "right" if gold_orig == "left" else "left"
                ok1 = j_orig.winner == gold_orig
                ok2 = j_swap.winner == gold_swap
                both_ok = ok1 and ok2
                obj_scenes += 1
                obj_total += 2
                obj_correct += int(ok1) + int(ok2)
                obj_both_ok += int(both_ok)

            records.append(
                {
                    "room": rnum,
                    "task_id": task_id,
                    "instruction": inst,
                    "style_a": style_a,
                    "style_b": style_b,
                    "gold_orig": gold_orig,
                    "orig_pred": j_orig.winner,
                    "orig_scores": [j_orig.left_score, j_orig.right_score],
                    "orig_evidence": j_orig.evidence,
                    "swap_pred": j_swap.winner,
                    "swap_scores": [j_swap.left_score, j_swap.right_score],
                    "swap_evidence": j_swap.evidence,
                    "order_consistent": cons,
                    "orig_ok": ok1,
                    "swap_ok": ok2,
                    "both_ok": both_ok,
                }
            )
        print(
            f"[Room {rnum:02d}/{len(rooms)}] obj_acc={obj_correct/max(obj_total,1):.3f} "
            f"obj_both_ok={obj_both_ok/max(obj_scenes,1):.3f} "
            f"all_consist={all_cons/max(all_scenes,1):.3f} pred_left={all_left/max(all_valid,1):.3f}",
            flush=True,
        )

    summary = {
        "benchmark": "funda_huisvijverlaan_15_virtual_staging",
        "model": args.model,
        "adapter_path": args.adapter_path,
        "rooms": len(rooms),
        "total_scene_tasks": all_scenes,
        "objective_scene_tasks": obj_scenes,
        "objective_accuracy": round(obj_correct / max(obj_total, 1), 4),
        "objective_both_ok": round(obj_both_ok / max(obj_scenes, 1), 4),
        "all_order_consistency": round(all_cons / max(all_scenes, 1), 4),
        "pred_left_rate": round(all_left / max(all_valid, 1), 4),
        "valid_binary_rate": round(all_valid / max(2 * all_scenes, 1), 4),
        "records": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
