#!/usr/bin/env python3
"""Rank Qwen-Image-2.1 candidate edits with LocalVLMReferee (both orders) into Flow-SFT and Flow-DPO datasets."""

import argparse
import json
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk

from halo.data.flow_editing import decode_flow_image
from scripts.image_referee.referee import DEFAULT_MODEL, LocalVLMReferee

DEFAULT_REFEREE_ADAPTER = "jschoormans/ministral3-8b-image-referee-v6-lora"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        required=True,
        help="Path to candidates_dataset written by scripts/inference/generate_qwen_image.py.",
    )
    parser.add_argument("--output_dir", required=True, help="Output root for flow_sft/ and flow_dpo/ DatasetDicts.")
    parser.add_argument("--referee_model", default=DEFAULT_MODEL, help="Base VLM referee checkpoint.")
    parser.add_argument("--referee_adapter", default=DEFAULT_REFEREE_ADAPTER, help="Trained referee LoRA adapter.")
    parser.add_argument(
        "--min_margin", type=float, default=1.0, help="Minimum average score margin to retain a DPO pair."
    )
    parser.add_argument("--test_fraction", type=float, default=0.1, help="Held-out evaluation split fraction.")
    return parser


def _judge_both_orders(
    referee: LocalVLMReferee,
    prompt: str,
    src_img,
    cand_a,
    cand_b,
) -> tuple[str | None, float, str]:
    ab = referee.judge_pairwise(prompt, src_img, cand_a, cand_b)
    ba = referee.judge_pairwise(prompt, src_img, cand_b, cand_a)
    if not ab.parsed or not ba.parsed:
        return None, 0.0, ""
    if ab.winner == "left" and ba.winner == "right":
        margin_ab = (ab.left_score or 0.0) - (ab.right_score or 0.0)
        margin_ba = (ba.right_score or 0.0) - (ba.left_score or 0.0)
        return "a", 0.5 * (margin_ab + margin_ba), ab.evidence
    if ab.winner == "right" and ba.winner == "left":
        margin_ab = (ab.right_score or 0.0) - (ab.left_score or 0.0)
        margin_ba = (ba.left_score or 0.0) - (ba.right_score or 0.0)
        return "b", 0.5 * (margin_ab + margin_ba), ab.evidence
    return None, 0.0, ""


def _split_records(records: list[dict], test_fraction: float) -> DatasetDict:
    if len(records) < 2 or test_fraction <= 0.0:
        return DatasetDict({"train": Dataset.from_list(records)})
    n_test = max(1, int(round(len(records) * test_fraction)))
    n_train = len(records) - n_test
    return DatasetDict(
        {
            "train": Dataset.from_list(records[:n_train]),
            "test": Dataset.from_list(records[n_train:]),
        }
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    cand_ds = load_from_disk(args.candidates)
    referee = LocalVLMReferee(
        model_name_or_path=args.referee_model,
        adapter_path=args.referee_adapter,
    )

    sft_rows: list[dict] = []
    dpo_rows: list[dict] = []

    for idx in range(len(cand_ds)):
        row = cand_ds[idx]
        candidates = row["candidates"]
        if len(candidates) < 2 or row.get("source_image") is None:
            continue
        prompt = str(row["prompt"])
        src_pil = decode_flow_image(row["source_image"])
        cand_pils = [decode_flow_image(item) for item in candidates]

        best_pair: tuple[int, int, float, str] | None = None
        wins = [0] * len(candidates)
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                verdict, margin, evidence = _judge_both_orders(referee, prompt, src_pil, cand_pils[i], cand_pils[j])
                if verdict == "a":
                    wins[i] += 1
                    if margin >= args.min_margin and (best_pair is None or margin > best_pair[2]):
                        best_pair = (i, j, margin, evidence)
                elif verdict == "b":
                    wins[j] += 1
                    if margin >= args.min_margin and (best_pair is None or margin > best_pair[2]):
                        best_pair = (j, i, margin, evidence)

        if best_pair is not None:
            win_idx, lose_idx, margin, evidence = best_pair
            dpo_rows.append(
                {
                    "prompt": prompt,
                    "source_image": row["source_image"],
                    "chosen_image": candidates[win_idx],
                    "rejected_image": candidates[lose_idx],
                    "margin": float(margin),
                    "evidence": evidence,
                }
            )
            top_idx = max(range(len(candidates)), key=lambda k: (wins[k], k == win_idx))
            sft_rows.append(
                {
                    "prompt": prompt,
                    "source_image": row["source_image"],
                    "target_image": candidates[top_idx],
                }
            )
        print(f"[{idx + 1}/{len(cand_ds)}] swap-consistent pairs so far: {len(dpo_rows)}")

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if sft_rows:
        _split_records(sft_rows, args.test_fraction).save_to_disk(str(out_root / "flow_sft"))
    if dpo_rows:
        _split_records(dpo_rows, args.test_fraction).save_to_disk(str(out_root / "flow_dpo"))

    summary = {
        "input_rows": len(cand_ds),
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "min_margin": args.min_margin,
        "referee_model": args.referee_model,
        "referee_adapter": args.referee_adapter,
    }
    (out_root / "pair_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(sft_rows)} Flow-SFT rows and {len(dpo_rows)} Flow-DPO pairs under {out_root}")


if __name__ == "__main__":
    main()
