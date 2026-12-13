"""Build a diverse, scene-split, high-margin Halo SFT-VLM dataset from TIGER-Lab/EditReward-Data."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Sequence, Value, load_dataset
from datasets import Image as HFImage
from PIL import Image

from scripts.image_referee.referee import build_pairwise_messages, resize_max_side


def to_jpeg_struct(img: Image.Image, quality: int = 90) -> dict:
    """Encode PIL image as compact JPEG bytes to prevent PyArrow 2GB BinaryArray overflow."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return {"bytes": buf.getvalue(), "path": None}

VOTE_MAP = {
    "leftvote": "left",
    "rightvote": "right",
}


def split_bucket(source_key: str, eval_fraction: float, seed: int) -> str:
    h = hashlib.sha256(f"{seed}:{source_key}".encode()).hexdigest()
    val = int(h[:8], 16) / 0xFFFFFFFF
    return "eval" if val < eval_fraction else "train"


def format_target_json(row: dict, winner: str) -> str:
    left_if = float(row["left_instruction_following_score"])
    left_qa = float(row["left_quality_aesthetic_score"])
    right_if = float(row["right_instruction_following_score"])
    right_qa = float(row["right_quality_aesthetic_score"])
    left_s = float(row["left_overall_score"])
    right_s = float(row["right_overall_score"])
    if winner == "left":
        evidence = (
            f"Candidate A (left) better follows the instruction and preserves quality "
            f"(IF {left_if:.1f} vs {right_if:.1f}, QA {left_qa:.1f} vs {right_qa:.1f})."
        )
    else:
        evidence = (
            f"Candidate B (right) better follows the instruction and preserves quality "
            f"(IF {right_if:.1f} vs {left_if:.1f}, QA {right_qa:.1f} vs {left_qa:.1f})."
        )
    # Score-first key order acts as structured chain-of-thought before committing to winner.
    return json.dumps(
        {
            "left_if": round(left_if, 1),
            "left_qa": round(left_qa, 1),
            "right_if": round(right_if, 1),
            "right_qa": round(right_qa, 1),
            "left_score": round(left_s, 1),
            "right_score": round(right_s, 1),
            "winner": winner,
            "evidence": evidence,
        },
        ensure_ascii=True,
    )


def build_editreward_splits(
    max_train: int = 2000,
    max_eval: int = 100,
    eval_fraction: float = 0.15,
    max_image_side: int = 512,
    seed: int = 42,
    augment_swap: bool = True,
    max_pairs_per_key_train: int = 2,
    max_pairs_per_key_eval: int = 1,
    min_score_margin_train: float = 1.5,
    min_score_margin_eval: float = 1.0,
    revision: str | None = None,
) -> DatasetDict:
    stream = load_dataset("TIGER-Lab/EditReward-Data", split="train", streaming=True, revision=revision)
    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    train_key_counts: Counter[str] = Counter()
    eval_key_counts: Counter[str] = Counter()

    for row in stream:
        winner = VOTE_MAP.get(str(row.get("vote_type", "")).strip().lower())
        if winner is None:
            continue

        left_s = float(row["left_overall_score"])
        right_s = float(row["right_overall_score"])
        margin = abs(left_s - right_s)
        # Ensure vote agrees with overall score direction
        if (winner == "left" and left_s <= right_s) or (winner == "right" and right_s <= left_s):
            continue

        source_key = str(row["key"])
        bucket = split_bucket(source_key, eval_fraction=eval_fraction, seed=seed)

        if bucket == "train":
            if len(train_rows) >= max_train:
                if len(eval_rows) >= max_eval:
                    break
                continue
            if margin < min_score_margin_train or train_key_counts[source_key] >= max_pairs_per_key_train:
                continue
            train_key_counts[source_key] += 1
        else:
            if len(eval_rows) >= max_eval:
                if len(train_rows) >= max_train:
                    break
                continue
            if margin < min_score_margin_eval or eval_key_counts[source_key] >= max_pairs_per_key_eval:
                continue
            eval_key_counts[source_key] += 1

        instruction = str(row["instruction"]).strip()
        src_img = to_jpeg_struct(resize_max_side(row["source_img"], max_image_side))
        left_img = to_jpeg_struct(resize_max_side(row["left_output_image"], max_image_side))
        right_img = to_jpeg_struct(resize_max_side(row["right_output_image"], max_image_side))

        orig_record = {
            "source_key": source_key,
            "order": "orig",
            "instruction": instruction,
            "winner": winner,
            "left_score": left_s,
            "right_score": right_s,
            "messages": build_pairwise_messages(instruction, assistant_json=format_target_json(row, winner)),
            "images": [src_img, left_img, right_img],
        }
        swapped_winner = "right" if winner == "left" else "left"
        swapped_row = {
            "left_overall_score": right_s,
            "right_overall_score": left_s,
            "left_instruction_following_score": row["right_instruction_following_score"],
            "right_instruction_following_score": row["left_instruction_following_score"],
            "left_quality_aesthetic_score": row["right_quality_aesthetic_score"],
            "right_quality_aesthetic_score": row["left_quality_aesthetic_score"],
        }
        swapped_record = {
            "source_key": source_key,
            "order": "swapped",
            "instruction": instruction,
            "winner": swapped_winner,
            "left_score": right_s,
            "right_score": left_s,
            "messages": build_pairwise_messages(
                instruction, assistant_json=format_target_json(swapped_row, swapped_winner)
            ),
            "images": [src_img, right_img, left_img],
        }

        if bucket == "train":
            train_rows.append(orig_record)
            if augment_swap and len(train_rows) < max_train:
                train_rows.append(swapped_record)
        else:
            eval_rows.append(orig_record)
            if augment_swap and len(eval_rows) < max_eval:
                eval_rows.append(swapped_record)

        if len(train_rows) >= max_train and len(eval_rows) >= max_eval:
            break

    print(
        f"Built diverse splits: train={len(train_rows)} ({len(train_key_counts)} unique scenes), "
        f"eval={len(eval_rows)} ({len(eval_key_counts)} unique scenes)"
    )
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
    return DatasetDict(
        {
            "train": Dataset.from_generator(lambda: (r for r in train_rows), features=features),
            "eval": Dataset.from_generator(lambda: (r for r in eval_rows), features=features),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export diverse EditReward-Data subset for Halo SFT-VLM.")
    parser.add_argument("--output_dir", type=Path, default=Path("/tmp/editreward_v2"))
    parser.add_argument("--push_to_hub", type=str, default="", help="Optional HF dataset repo id (private).")
    parser.add_argument("--max_train", type=int, default=2000)
    parser.add_argument("--max_eval", type=int, default=100)
    parser.add_argument("--max_image_side", type=int, default=512)
    parser.add_argument("--min_margin_train", type=float, default=1.5)
    parser.add_argument("--min_margin_eval", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", type=str, default=None, help="Pin the source dataset revision.")
    args = parser.parse_args()

    ds = build_editreward_splits(
        max_train=args.max_train,
        max_eval=args.max_eval,
        max_image_side=args.max_image_side,
        min_score_margin_train=args.min_margin_train,
        min_score_margin_eval=args.min_margin_eval,
        seed=args.seed,
        revision=args.revision,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(args.output_dir))
    manifest = [
        {
            "source_key": row["source_key"],
            "order": row["order"],
            "instruction": row["instruction"],
            "gold_winner": row["winner"],
        }
        for row in ds["eval"].remove_columns("images")
    ]
    (args.output_dir / "eval_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved dataset to {args.output_dir}: train={len(ds['train'])}, eval={len(ds['eval'])}")

    if args.push_to_hub:
        ds.push_to_hub(args.push_to_hub, private=True)
        print(f"Pushed private dataset to https://huggingface.co/datasets/{args.push_to_hub}")


if __name__ == "__main__":
    main()
