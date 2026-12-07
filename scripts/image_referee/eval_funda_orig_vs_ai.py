"""Compare Base vs Finetuned VLM Referee on Original Funda room vs. AI-staged room.

For each of the 12 rooms in out/funda_huisvijverlaan_15/manifest.json, presents:
  - Source: original_funda.jpg (real unedited room)
  - Candidates: original_funda.jpg vs. AI-staged (<style>.jpg) in BOTH orders
to test whether Base vs. SFT v6-targeted consistently judge styling quality vs.
architectural/proportion preservation (windows, walls, doors, ceiling, layout).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from scripts.image_referee.referee import DEFAULT_MODEL, LocalVLMReferee

STYLES = [
    ("japandi", "Japandi (minimalist Japanese-Scandinavian warmth)"),
    ("industrieel", "Industrial (Industrieel)"),
    ("hotelchic", "Hotel Chic"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VLM referee on Original vs. AI-staged Funda rooms.")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    rooms = manifest["rooms"]
    referee = LocalVLMReferee(model_name_or_path=args.model, adapter_path=args.adapter_path)

    records = []
    scenes = 0
    cons_count = 0
    both_ai = 0
    both_orig = 0
    left_picks = 0
    valid_bin = 0

    for room in rooms:
        rnum = room["room"]
        rdir = args.data_dir / f"room_{rnum:02d}"
        orig_img = Image.open(rdir / "original_funda.jpg").convert("RGB")

        for style_key, style_label in STYLES:
            ai_img = Image.open(rdir / f"{style_key}.jpg").convert("RGB")
            inst = (
                f"Restyle the furniture and decor of this room in {style_label} interior style "
                "while strictly preserving every architectural element (walls, windows, doors, "
                "ceiling, floor layout, and room proportions) with zero hallucinated or distorted structure."
            )

            # Order 1: Left = Original, Right = AI-staged
            j_orig = referee.judge_pairwise(inst, orig_img, orig_img, ai_img)
            # Order 2: Left = AI-staged, Right = Original
            j_swap = referee.judge_pairwise(inst, orig_img, ai_img, orig_img)

            # Map winner to semantic choice ("original" vs "ai_staged")
            pick1 = "original" if j_orig.winner == "left" else ("ai_staged" if j_orig.winner == "right" else j_orig.winner)
            pick2 = "ai_staged" if j_swap.winner == "left" else ("original" if j_swap.winner == "right" else j_swap.winner)

            cons = pick1 in ("original", "ai_staged") and pick1 == pick2
            scenes += 1
            cons_count += int(cons)
            if cons and pick1 == "ai_staged":
                both_ai += 1
            elif cons and pick1 == "original":
                both_orig += 1

            for j in (j_orig, j_swap):
                if j.winner in ("left", "right"):
                    valid_bin += 1
                    left_picks += int(j.winner == "left")

            records.append(
                {
                    "room": rnum,
                    "style": style_key,
                    "style_label": style_label,
                    "instruction": inst,
                    "orig_order_winner": j_orig.winner,
                    "orig_order_choice": pick1,
                    "orig_order_scores": [j_orig.left_score, j_orig.right_score],
                    "orig_order_evidence": j_orig.evidence,
                    "swap_order_winner": j_swap.winner,
                    "swap_order_choice": pick2,
                    "swap_order_scores": [j_swap.left_score, j_swap.right_score],
                    "swap_order_evidence": j_swap.evidence,
                    "order_consistent": cons,
                    "consistent_choice": pick1 if cons else "inconsistent",
                }
            )
        print(
            f"[Room {rnum:02d}/{len(rooms)}] consist={cons_count/scenes:.3f} "
            f"both_ai={both_ai}/{scenes} both_orig={both_orig}/{scenes} "
            f"pred_left={left_picks/max(valid_bin,1):.3f}",
            flush=True,
        )

    summary = {
        "benchmark": "funda_original_vs_ai_staged",
        "model": args.model,
        "adapter_path": args.adapter_path,
        "rooms": len(rooms),
        "total_pairs": scenes,
        "order_consistency": round(cons_count / max(scenes, 1), 4),
        "consistent_ai_staged": both_ai,
        "consistent_original": both_orig,
        "inconsistent": scenes - cons_count,
        "pred_left_rate": round(left_picks / max(valid_bin, 1), 4),
        "valid_binary_rate": round(valid_bin / max(2 * scenes, 1), 4),
        "records": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
