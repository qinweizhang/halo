"""Build private-Hub-ready SFT and SMPO configurations from a frozen Blender set."""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Sequence, Value
from datasets import Image as HFImage
from PIL import Image

from scripts.image_referee.blender.training import validate_training_set
from scripts.image_referee.referee import build_pairwise_messages


def image_bytes(path: Path) -> dict:
    with Image.open(path) as image:
        buffer = io.BytesIO()
        image.convert("RGB").resize((384, 384), Image.Resampling.LANCZOS).save(
            buffer, format="JPEG", quality=80, optimize=True
        )
    return {"bytes": buffer.getvalue(), "path": None}


def target_json(winner: str, defect: dict) -> str:
    bad_candidate = "right" if winner == "left" else "left"
    scores = {winner: (5, 5), bad_candidate: (3, 2)}
    left_if, left_qa = scores["left"]
    right_if, right_qa = scores["right"]
    defect_word = {"compress": "compressed", "stretch": "stretched"}[defect["operation"]]
    evidence = (
        f"The {winner} candidate follows the recoloring instruction and preserves the object's proportions; "
        f"the {bad_candidate} candidate is visibly {defect_word} along {defect['axis']}."
    )
    return json.dumps(
        {
            "left_if": left_if,
            "left_qa": left_qa,
            "right_if": right_if,
            "right_qa": right_qa,
            "left_score": left_if + left_qa,
            "right_score": right_if + right_qa,
            "winner": winner,
            "evidence": evidence,
        },
        ensure_ascii=True,
    )


def invert_target(text: str) -> str:
    result = json.loads(text)
    result["winner"] = "right" if result["winner"] == "left" else "left"
    for left, right in (("left_if", "right_if"), ("left_qa", "right_qa"), ("left_score", "right_score")):
        result[left], result[right] = result[right], result[left]
    winner = result["winner"]
    result["evidence"] = f"The {winner} candidate is preferable and better preserves the requested edit."
    return json.dumps(result, ensure_ascii=True)


def build_sft_row(root: Path, record: dict, order: str) -> dict:
    correct = record["correct_candidate"]
    left, right = ("a", "b") if order == "orig" else ("b", "a")
    winner = "left" if correct == left else "right"
    messages = build_pairwise_messages(record["instruction"])
    messages.append({"role": "assistant", "content": target_json(winner, record["defect"])})
    return {
        "scene_id": record["scene_id"],
        "order": order,
        "winner": winner,
        "instruction": record["instruction"],
        "messages": messages,
        "images": [
            image_bytes(root / record["source"]),
            image_bytes(root / record["candidates"][left]),
            image_bytes(root / record["candidates"][right]),
        ],
    }


def make_features() -> Features:
    return Features(
        {
            "scene_id": Value("string"),
            "order": Value("string"),
            "winner": Value("string"),
            "instruction": Value("string"),
            "messages": [{"role": Value("string"), "content": Value("string")}],
            "images": Sequence(HFImage()),
        }
    )


def build_datasets(root: Path) -> tuple[DatasetDict, DatasetDict, dict]:
    records, config = validate_training_set(root)
    rows = {"train": [], "test": []}
    winners = {split: Counter() for split in rows}
    for record in records:
        split = record["split"]
        for order in ("orig", "swapped"):
            row = build_sft_row(root, record, order)
            rows[split].append(row)
            winners[split][row["winner"]] += 1
    if any(abs(counts["left"] - counts["right"]) > 1 for counts in winners.values()):
        raise ValueError(f"Swap augmentation did not balance winning positions: {winners}")
    features = make_features()
    sft = DatasetDict({name: Dataset.from_list(values, features=features) for name, values in rows.items()})
    preference_rows = {"train": [], "test": []}
    for split, dataset in sft.items():
        for row in dataset:
            messages = row["messages"]
            chosen_text = messages[-1]["content"]
            preference_rows[split].append(
                {
                    "scene_id": row["scene_id"],
                    "order": row["order"],
                    "chosen": [*messages[:-1], {"role": "assistant", "content": chosen_text}],
                    "rejected": [*messages[:-1], {"role": "assistant", "content": invert_target(chosen_text)}],
                    "images": row["images"],
                }
            )
    preference_features = Features(
        {
            "scene_id": Value("string"),
            "order": Value("string"),
            "chosen": [{"role": Value("string"), "content": Value("string")}],
            "rejected": [{"role": Value("string"), "content": Value("string")}],
            "images": Sequence(HFImage()),
        }
    )
    smpo = DatasetDict(
        {name: Dataset.from_list(values, features=preference_features) for name, values in preference_rows.items()}
    )
    summary = {
        "stage": "training",
        "scenes": len(records),
        "scene_splits": dict(Counter(record["split"] for record in records)),
        "rows": {name: len(dataset) for name, dataset in sft.items()},
        "winner_positions": {name: dict(counts) for name, counts in winners.items()},
        "all_images_per_row": 3,
        "training_image_size_px": 384,
        "training_image_format": "JPEG quality 80",
        "candidate_order_augmentation": ["orig", "swapped"],
        "configuration": config,
    }
    return sft, smpo, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--push-to-hub", help="Private dataset repository id, e.g. qzhang/blender-referee-training-v1")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    sft, smpo, summary = build_datasets(args.source)
    args.output.mkdir(parents=True)
    sft.save_to_disk(str(args.output / "sft"))
    smpo.save_to_disk(str(args.output / "smpo"))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.push_to_hub:
        sft.push_to_hub(args.push_to_hub, config_name="sft", set_default=True, private=True)
        smpo.push_to_hub(args.push_to_hub, config_name="smpo", private=True)
        print(f"Pushed private SFT and SMPO configurations to {args.push_to_hub}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
