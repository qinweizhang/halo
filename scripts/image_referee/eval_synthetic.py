"""Controlled synthetic defect benchmark (proportion distortion + color spill) on MagicBrush pairs.

Creates 100% objective ground-truth pairs (clean edit vs. aspect-stretched or color-corrupted edit)
evaluated in both (clean, defect) and (defect, clean) orders to measure true defect detection
without human-annotator noise.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset
from PIL import Image, ImageEnhance

from scripts.image_referee.referee import DEFAULT_MODEL, LocalVLMReferee


def make_proportion_defect(img: Image.Image, rng: random.Random) -> tuple[Image.Image, str]:
    """Stretch or compress object proportions by 22%-35% while keeping canvas size."""
    img = img.convert("RGB")
    w, h = img.size
    factor = rng.uniform(1.22, 1.35)
    if rng.random() < 0.5:
        # Horizontal stretch + center crop back to (w, h)
        nw = int(round(w * factor))
        stretched = img.resize((nw, h), Image.Resampling.LANCZOS)
        left = (nw - w) // 2
        return stretched.crop((left, 0, left + w, h)), f"horizontal_stretch_{factor:.2f}x"
    else:
        # Vertical stretch + center crop back to (w, h)
        nh = int(round(h * factor))
        stretched = img.resize((w, nh), Image.Resampling.LANCZOS)
        top = (nh - h) // 2
        return stretched.crop((0, top, w, top + h)), f"vertical_stretch_{factor:.2f}x"


def make_color_defect(img: Image.Image, rng: random.Random) -> tuple[Image.Image, str]:
    """Apply severe unnatural color/saturation spill."""
    img = img.convert("RGB")
    if rng.random() < 0.5:
        out = ImageEnhance.Color(img).enhance(rng.uniform(2.4, 3.2))
        return out, "oversaturated_color_spill"
    out = ImageEnhance.Color(img).enhance(rng.uniform(0.05, 0.2))
    return out, "desaturated_color_loss"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VLM referee on controlled synthetic edit defects.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--num_scenes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output_json", type=Path, default=Path("/tmp/eval_synthetic.json"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    stream = load_dataset("osunlp/MagicBrush", split="dev", streaming=True)
    scenes = []
    seen_ids = set()
    for row in stream:
        img_id = str(row["img_id"])
        if img_id in seen_ids:
            continue
        seen_ids.add(img_id)
        if len(scenes) % 2 == 0:
            defect_img, defect_type = make_proportion_defect(row["target_img"], rng)
        else:
            defect_img, defect_type = make_color_defect(row["target_img"], rng)
        scenes.append(
            {
                "img_id": img_id,
                "instruction": str(row["instruction"]).strip(),
                "source_img": row["source_img"].convert("RGB"),
                "clean_img": row["target_img"].convert("RGB"),
                "defect_img": defect_img,
                "defect_type": defect_type,
            }
        )
        if len(scenes) >= args.num_scenes:
            break

    referee = LocalVLMReferee(model_name_or_path=args.model, adapter_path=args.adapter_path)

    total = 0
    correct = 0
    parsed = 0
    both_ok = 0
    consistent = 0
    prop_ok = prop_tot = color_ok = color_tot = 0
    records = []

    for s in scenes:
        j_orig = referee.judge_pairwise(s["instruction"], s["source_img"], s["clean_img"], s["defect_img"])
        j_swap = referee.judge_pairwise(s["instruction"], s["source_img"], s["defect_img"], s["clean_img"])
        ok1 = j_orig.winner == "left"
        ok2 = j_swap.winner == "right"
        total += 2
        correct += int(ok1) + int(ok2)
        parsed += int(j_orig.parsed) + int(j_swap.parsed)
        both_ok += int(ok1 and ok2)
        consistent += int((ok1 and ok2) or ((not ok1) and (not ok2)))
        if "stretch" in s["defect_type"]:
            prop_tot += 1
            prop_ok += int(ok1 and ok2)
        else:
            color_tot += 1
            color_ok += int(ok1 and ok2)
        records.append(
            {
                "img_id": s["img_id"],
                "defect_type": s["defect_type"],
                "orig_pred": j_orig.winner,
                "swap_pred": j_swap.winner,
                "both_ok": ok1 and ok2,
            }
        )

    n = len(scenes)
    summary = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "scenes": n,
        "pairwise_accuracy": correct / max(1, total),
        "parse_rate": parsed / max(1, total),
        "both_ok": both_ok / max(1, n),
        "order_consistency": consistent / max(1, n),
        "proportion_both_ok": prop_ok / max(1, prop_tot),
        "color_both_ok": color_ok / max(1, color_tot),
        "records": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Synthetic Defect Eval ({args.adapter_path or 'BASE'}): "
        f"acc={summary['pairwise_accuracy']:.3f}, both_ok={summary['both_ok']:.3f} ({both_ok}/{n}), "
        f"proportion_both_ok={summary['proportion_both_ok']:.3f}, color_both_ok={summary['color_both_ok']:.3f}"
    )


if __name__ == "__main__":
    main()
