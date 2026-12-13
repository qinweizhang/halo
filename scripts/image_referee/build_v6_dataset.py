"""Build v6 mixed dataset: cached EditReward-Data (4k rows) + 1,000 controlled MagicBrush-train defect rows.

Uses ONLY MagicBrush `train` split so `dev` split in eval_synthetic.py stays 100% unseen.
Covers three controlled failure modes: proportion distortion, color spill/loss, and background drift.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import Dataset, Features, Sequence, Value, concatenate_datasets, load_dataset, load_from_disk
from datasets import Image as HFImage
from PIL import Image, ImageEnhance, ImageFilter

from scripts.image_referee.dataset import to_jpeg_struct
from scripts.image_referee.referee import build_pairwise_messages, resize_max_side


def make_proportion_defect(img: Image.Image, rng: random.Random) -> tuple[Image.Image, str]:
    img = img.convert("RGB")
    w, h = img.size
    factor = rng.uniform(1.16, 1.36)
    if rng.random() < 0.5:
        nw = int(round(w * factor))
        stretched = img.resize((nw, h), Image.Resampling.LANCZOS)
        left = (nw - w) // 2
        return stretched.crop((left, 0, left + w, h)), "proportion distortion (horizontal stretch)"
    nh = int(round(h * factor))
    stretched = img.resize((w, nh), Image.Resampling.LANCZOS)
    top = (nh - h) // 2
    return stretched.crop((0, top, w, top + h)), "proportion distortion (vertical stretch)"


def make_color_defect(img: Image.Image, rng: random.Random) -> tuple[Image.Image, str]:
    img = img.convert("RGB")
    if rng.random() < 0.5:
        return ImageEnhance.Color(img).enhance(rng.uniform(2.2, 3.2)), "unnatural color oversaturation/spill"
    return ImageEnhance.Color(img).enhance(rng.uniform(0.05, 0.25)), "severe color desaturation"


def make_background_defect(img: Image.Image, mask_img: Image.Image | None, rng: random.Random) -> tuple[Image.Image, str]:
    img = img.convert("RGB")
    corrupted = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.5, 4.5)))
    corrupted = ImageEnhance.Brightness(corrupted).enhance(rng.uniform(0.55, 0.75))
    if mask_img is not None:
        m = mask_img.convert("L").resize(img.size)
        # Keep edited region (white in mask) intact, corrupt surrounding background
        return Image.composite(img, corrupted, m), "unrequested blur and darkening of surrounding background"
    return corrupted, "unrequested global blur and darkening"


def make_json(winner: str, defect_desc: str) -> str:
    if winner == "left":
        return json.dumps(
            {
                "left_if": 4.5,
                "left_qa": 4.5,
                "right_if": 2.5,
                "right_qa": 2.0,
                "left_score": 9.0,
                "right_score": 4.5,
                "winner": "left",
                "evidence": f"Candidate A (left) is clean, while Candidate B (right) introduces {defect_desc}.",
            },
            ensure_ascii=True,
        )
    return json.dumps(
        {
            "left_if": 2.5,
            "left_qa": 2.0,
            "right_if": 4.5,
            "right_qa": 4.5,
            "left_score": 4.5,
            "right_score": 9.0,
            "winner": "right",
            "evidence": f"Candidate B (right) is clean, while Candidate A (left) introduces {defect_desc}.",
        },
        ensure_ascii=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v6 mixed EditReward + MagicBrush-train defect dataset.")
    parser.add_argument("--editreward_dir", type=Path, default=Path("/outputs/datasets/editreward_v3/train"))
    parser.add_argument("--output_dir", type=Path, default=Path("/outputs/datasets/editreward_v6_mixed"))
    parser.add_argument("--num_synth_scenes", type=int, default=500, help="500 scenes x 2 orders = 1000 synth rows.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    base_ds = load_from_disk(str(args.editreward_dir))
    base_raw = base_ds.cast_column("images", Sequence(HFImage(decode=False)))

    stream = load_dataset("osunlp/MagicBrush", split="train", streaming=True)
    synth_rows: list[dict] = []
    seen_ids = set()
    for row in stream:
        img_id = str(row["img_id"])
        if img_id in seen_ids:
            continue
        seen_ids.add(img_id)
        idx = len(seen_ids) - 1
        # 50% proportion distortion, 25% color spill, 25% background corruption
        if idx % 4 in (0, 1):
            defect_img, defect_desc = make_proportion_defect(row["target_img"], rng)
        elif idx % 4 == 2:
            defect_img, defect_desc = make_color_defect(row["target_img"], rng)
        else:
            defect_img, defect_desc = make_background_defect(row["target_img"], row.get("mask_img"), rng)

        instruction = str(row["instruction"]).strip()
        src_j = to_jpeg_struct(resize_max_side(row["source_img"], 512))
        clean_j = to_jpeg_struct(resize_max_side(row["target_img"], 512))
        defect_j = to_jpeg_struct(resize_max_side(defect_img, 512))

        synth_rows.append(
            {
                "source_key": f"mb_{img_id}",
                "order": "orig",
                "instruction": instruction,
                "winner": "left",
                "left_score": 9.0,
                "right_score": 4.5,
                "messages": build_pairwise_messages(instruction, assistant_json=make_json("left", defect_desc)),
                "images": [src_j, clean_j, defect_j],
            }
        )
        synth_rows.append(
            {
                "source_key": f"mb_{img_id}",
                "order": "swapped",
                "instruction": instruction,
                "winner": "right",
                "left_score": 4.5,
                "right_score": 9.0,
                "messages": build_pairwise_messages(instruction, assistant_json=make_json("right", defect_desc)),
                "images": [src_j, defect_j, clean_j],
            }
        )
        if len(seen_ids) >= args.num_synth_scenes:
            break

    features = Features(
        {
            "source_key": Value("string"),
            "order": Value("string"),
            "instruction": Value("string"),
            "winner": Value("string"),
            "left_score": Value("float32"),
            "right_score": Value("float32"),
            "messages": [{"role": Value("string"), "content": Value("string")}],
            "images": Sequence(HFImage()),
        }
    )
    synth_ds = Dataset.from_generator(lambda: (r for r in synth_rows), features=features)
    synth_raw = synth_ds.cast_column("images", Sequence(HFImage(decode=False)))
    mixed = concatenate_datasets([base_raw, synth_raw]).shuffle(seed=args.seed)
    mixed = mixed.cast_column("images", Sequence(HFImage(decode=True)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mixed.save_to_disk(str(args.output_dir))
    print(f"Saved v6 mixed dataset to {args.output_dir}: {len(mixed)} rows (4000 EditReward + {len(synth_rows)} synth)")


if __name__ == "__main__":
    main()
