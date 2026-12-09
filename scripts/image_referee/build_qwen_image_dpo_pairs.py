#!/usr/bin/env python3
"""Rank Qwen-Image-2.1 candidate edits with LocalVLMReferee (both orders) into Flow-SFT and Flow-DPO datasets."""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from PIL import Image as PILImage

from halo.data.flow_editing import decode_flow_image
from scripts.image_referee.referee import (
    DEFAULT_MODEL,
    PAIRWISE_SYSTEM_PROMPT,
    LocalVLMReferee,
    PairwiseJudgment,
    build_pairwise_user_text,
    parse_pairwise_judgment,
    resize_max_side,
)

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


def _judge_batch_pairwise(
    referee: LocalVLMReferee,
    prompt: str,
    src_img: PILImage.Image,
    pairs: list[tuple[PILImage.Image, PILImage.Image]],
    chunk_size: int = 6,
) -> list[PairwiseJudgment]:
    """Run all ordered pairwise judgments for one scene in batched VLM generate chunks (with sequential fallback)."""
    messages = [
        {"role": "system", "content": PAIRWISE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": build_pairwise_user_text(prompt)},
            ],
        },
    ]
    all_judgments: list[PairwiseJudgment] = []
    src_resized = resize_max_side(src_img, referee.max_image_side)
    rendered_prompt = referee.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    for start in range(0, len(pairs), chunk_size):
        chunk = pairs[start : start + chunk_size]
        try:
            nested_imgs = [
                [
                    src_resized,
                    resize_max_side(left_im, referee.max_image_side),
                    resize_max_side(right_im, referee.max_image_side),
                ]
                for left_im, right_im in chunk
            ]
            inputs = referee.processor(
                text=[rendered_prompt] * len(chunk),
                images=nested_imgs,
                padding=True,
                return_tensors="pt",
            ).to(referee.model.device)
            prompt_width = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out_ids = referee.model.generate(
                    **inputs,
                    max_new_tokens=referee.max_new_tokens,
                    do_sample=False,
                )
            chunk_res = [
                parse_pairwise_judgment(
                    referee.processor.decode(out_ids[row_idx, prompt_width:], skip_special_tokens=True)
                )
                for row_idx in range(len(chunk))
            ]
            if len(chunk_res) == len(chunk):
                all_judgments.extend(chunk_res)
                continue
        except Exception as exc:
            print(f"[batch referee fallback to sequential: {type(exc).__name__}: {exc}]")
        all_judgments.extend(referee.judge_pairwise(prompt, src_img, left_im, right_im) for left_im, right_im in chunk)
    return all_judgments


def _resolve_swap_consistent_pair(ab: PairwiseJudgment, ba: PairwiseJudgment) -> tuple[str | None, float, str]:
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
    all_consistent_margins: list[float] = []

    for idx in range(len(cand_ds)):
        row = cand_ds[idx]
        candidates = row["candidates"]
        if len(candidates) < 2 or row.get("source_image") is None:
            continue
        prompt = str(row["prompt"])
        src_pil = decode_flow_image(row["source_image"])
        cand_pils = [decode_flow_image(item) for item in candidates]

        unordered_indices: list[tuple[int, int]] = []
        ordered_image_pairs: list[tuple[PILImage.Image, PILImage.Image]] = []
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                unordered_indices.append((i, j))
                ordered_image_pairs.append((cand_pils[i], cand_pils[j]))
                ordered_image_pairs.append((cand_pils[j], cand_pils[i]))

        judgments = _judge_batch_pairwise(referee, prompt, src_pil, ordered_image_pairs)

        best_pair: tuple[int, int, float, str] | None = None
        best_any_margin = 0.0
        wins = [0] * len(candidates)
        for pair_pos, (i, j) in enumerate(unordered_indices):
            ab = judgments[2 * pair_pos]
            ba = judgments[2 * pair_pos + 1]
            verdict, margin, evidence = _resolve_swap_consistent_pair(ab, ba)
            if verdict == "a":
                wins[i] += 1
                best_any_margin = max(best_any_margin, margin)
                if margin >= args.min_margin and (best_pair is None or margin > best_pair[2]):
                    best_pair = (i, j, margin, evidence)
            elif verdict == "b":
                wins[j] += 1
                best_any_margin = max(best_any_margin, margin)
                if margin >= args.min_margin and (best_pair is None or margin > best_pair[2]):
                    best_pair = (j, i, margin, evidence)
        if best_any_margin > 0.0:
            all_consistent_margins.append(round(float(best_any_margin), 3))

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

    kept_margins = [r["margin"] for r in dpo_rows]
    summary = {
        "input_rows": len(cand_ds),
        "scenes_with_any_consistent_pair": len(all_consistent_margins),
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "min_margin": args.min_margin,
        "mean_kept_margin": round(sum(kept_margins) / len(kept_margins), 4) if kept_margins else None,
        "referee_model": args.referee_model,
        "referee_adapter": args.referee_adapter,
    }
    (out_root / "pair_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(sft_rows)} Flow-SFT rows and {len(dpo_rows)} Flow-DPO pairs under {out_root}")


if __name__ == "__main__":
    main()
