"""Convert an EditReward SFT dataset into a Halo VLM SMPO preference dataset (chosen vs inverted rejected)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset, Features, Sequence, Value, load_from_disk
from datasets import Image as HFImage


def invert_verdict_json(assistant_text: str) -> str:
    data = json.loads(assistant_text)
    orig_winner = data["winner"]
    inv_winner = "right" if orig_winner == "left" else "left"
    left_if, right_if = data["right_if"], data["left_if"]
    left_qa, right_qa = data["right_qa"], data["left_qa"]
    left_s, right_s = data["right_score"], data["left_score"]
    if inv_winner == "left":
        evidence = (
            f"Candidate A (left) better follows the instruction and preserves quality "
            f"(IF {left_if:.1f} vs {right_if:.1f}, QA {left_qa:.1f} vs {right_qa:.1f})."
        )
    else:
        evidence = (
            f"Candidate B (right) better follows the instruction and preserves quality "
            f"(IF {right_if:.1f} vs {left_if:.1f}, QA {right_qa:.1f} vs {left_qa:.1f})."
        )
    return json.dumps(
        {
            "left_if": left_if,
            "left_qa": left_qa,
            "right_if": right_if,
            "right_qa": right_qa,
            "left_score": left_s,
            "right_score": right_s,
            "winner": inv_winner,
            "evidence": evidence,
        },
        ensure_ascii=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Halo VLM SMPO dataset from cached SFT EditReward dataset.")
    parser.add_argument("--input_dir", type=Path, default=Path("/outputs/datasets/editreward_v3/train"))
    parser.add_argument("--output_dir", type=Path, default=Path("/outputs/datasets/editreward_v3_smpo"))
    args = parser.parse_args()

    src = load_from_disk(str(args.input_dir))
    raw_src = src.cast_column("images", Sequence(HFImage(decode=False)))

    def gen():
        for row in raw_src:
            msgs = row["messages"]
            prompt_msgs = msgs[:-1]
            chosen_text = msgs[-1]["content"]
            rejected_text = invert_verdict_json(chosen_text)
            yield {
                "chosen": [*prompt_msgs, {"role": "assistant", "content": chosen_text}],
                "rejected": [*prompt_msgs, {"role": "assistant", "content": rejected_text}],
                "images": row["images"],
            }

    features = Features(
        {
            "chosen": [{"role": Value("string"), "content": Value("string")}],
            "rejected": [{"role": Value("string"), "content": Value("string")}],
            "images": Sequence(HFImage()),
        }
    )
    ds = Dataset.from_generator(gen, features=features)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(args.output_dir))
    print(f"Saved SMPO VLM dataset to {args.output_dir}: {len(ds)} preference pairs")


if __name__ == "__main__":
    main()
