#!/usr/bin/env python3
"""Blind bidirectional image-editing benchmark comparing Base Qwen-Image-2.1, Flow-SFT, and Flow-DPO.

Evaluates on:
  1. Disjoint in-domain held-out scenes from an EditReward save_to_disk split (`--id_eval_dataset`), and/or
  2. External out-of-distribution task-stratified scenes from public `EditScore/EditReward-Bench` (`--ood_scenes`).

All three policies share identical Qwen3-VL + VAE conditioning and per-scene RNG seeds, and every head-to-head
matchup is judged in both `(A, B)` and `(B, A)` orders by the VLM referee to eliminate position bias.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from peft import PeftModel
from PIL import Image as PILImage

from halo.models.qwen_image.pipeline_qwen_image import (
    VAE_SCALE_FACTOR,
    QwenImage21Pipeline,
    resolve_image_dimensions,
)
from scripts.image_referee.eval_editreward_bench import load_stratified_scenes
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


def _decode_pil(raw: Any) -> PILImage.Image:
    if isinstance(raw, PILImage.Image):
        return raw.convert("RGB")
    if isinstance(raw, dict) and raw.get("bytes") is not None:
        return PILImage.open(io.BytesIO(raw["bytes"])).convert("RGB")
    if isinstance(raw, (str, Path)):
        return PILImage.open(raw).convert("RGB")
    raise ValueError(f"Unsupported image object of type {type(raw).__name__}")


def load_id_eval_scenes(
    dataset_ref: str | Path, max_scenes: int, forbidden_keys: set[str] | None = None
) -> list[dict]:
    """Load unique held-out scenes from a local EditReward split or public Hub repo and assert zero train overlap."""
    local_path = Path(dataset_ref)
    loaded = load_from_disk(str(local_path)) if local_path.exists() else load_dataset(str(dataset_ref))
    if isinstance(loaded, DatasetDict):
        for split_name in ("eval", "test", "train"):
            if split_name in loaded:
                eval_ds = loaded[split_name]
                break
        else:
            eval_ds = next(iter(loaded.values()))
    else:
        eval_ds = loaded
    scenes: list[dict] = []
    seen: set[str] = set()
    for idx in range(len(eval_ds)):
        row = eval_ds[idx]
        if row.get("order") not in (None, "orig"):
            continue
        key = str(row.get("source_key", f"id_{idx}"))
        if forbidden_keys and key in forbidden_keys:
            raise RuntimeError(f"Data leakage detected: eval source_key {key!r} appeared in training split.")
        if key in seen:
            continue
        seen.add(key)
        src_img = _decode_pil(row["images"][0]) if "images" in row else _decode_pil(row["source_image"])
        prompt = str(row.get("instruction") or row.get("prompt")).strip()
        scenes.append(
            {
                "benchmark": "id_editreward_eval",
                "key": key,
                "task_type": "editreward_heldout",
                "prompt": prompt,
                "source_image": src_img,
            }
        )
        if len(scenes) >= max_scenes:
            break
    return scenes


def load_ood_bench_scenes(num_scenes: int) -> list[dict]:
    """Load task-stratified unseen scenes from external `EditScore/EditReward-Bench`."""
    if num_scenes <= 0:
        return []
    raw_scenes = load_stratified_scenes(num_scenes=num_scenes)
    return [
        {
            "benchmark": "ood_editreward_bench",
            "key": f"erbench:{item['key']}",
            "task_type": str(item["task_type"]),
            "prompt": str(item["instruction"]).strip(),
            "source_image": item["input_image"].convert("RGB"),
        }
        for item in raw_scenes
    ]


def generate_all_edits(
    scenes: list[dict],
    *,
    model_name_or_path: str,
    sft_adapter_path: str | None,
    dpo_adapter_path: str,
    resolution: int,
    steps: int,
    seed: int,
    renders_dir: Path,
    gallery_dir: Path,
    max_gallery_scenes: int,
) -> list[dict]:
    """Generate Base, optional Flow-SFT, and Flow-DPO edits for every scene using shared conditioning and seeds."""
    renders_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir.mkdir(parents=True, exist_ok=True)
    has_sft = bool(sft_adapter_path)
    tags = ("source", "base", "flow_sft", "flow_dpo") if has_sft else ("source", "base", "flow_dpo")

    # Fast path if all scenes were already rendered on a prior attempt
    all_cached = all(
        all((renders_dir / f"scene_{idx:03d}_{tag}.jpg").is_file() for tag in tags) for idx in range(len(scenes))
    )
    pipe: QwenImage21Pipeline | None = None
    if not all_cached:
        pipe = QwenImage21Pipeline.from_pretrained(
            model_name_or_path,
            adapter_path=sft_adapter_path if has_sft else dpo_adapter_path,
            dtype=torch.bfloat16,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        assert isinstance(pipe.transformer, PeftModel)
        if has_sft:
            pipe.transformer.load_adapter(str(dpo_adapter_path), adapter_name="dpo", is_trainable=False)
        pipe.transformer.to(next(pipe.vae.parameters()).device, dtype=torch.bfloat16)
        pipe.transformer.eval()

    multiple = VAE_SCALE_FACTOR * 2
    rendered: list[dict] = []

    for idx, scene in enumerate(scenes):
        src_img: PILImage.Image = scene["source_image"]
        prompt: str = scene["prompt"]
        scene_seed = seed + idx * 17
        r_paths = {tag: renders_dir / f"scene_{idx:03d}_{tag}.jpg" for tag in tags}

        if all(p.is_file() for p in r_paths.values()):
            base_img = PILImage.open(r_paths["base"]).convert("RGB")
            sft_img = PILImage.open(r_paths["flow_sft"]).convert("RGB") if has_sft else None
            dpo_img = PILImage.open(r_paths["flow_dpo"]).convert("RGB")
        else:
            assert pipe is not None
            assert isinstance(pipe.transformer, PeftModel)
            cand_w, cand_h = resolve_image_dimensions(resolution * resolution, src_img.size[0] / src_img.size[1])
            cand_w = (cand_w // multiple) * multiple
            cand_h = (cand_h // multiple) * multiple

            cond = pipe.encode_conditions(
                prompt,
                condition_images=[src_img],
                output_resolution=resolution,
                fixed_width=cand_w,
                fixed_height=cand_h,
            )

            if not r_paths["source"].is_file():
                src_img.convert("RGB").save(r_paths["source"], format="JPEG", quality=92)

            if not r_paths["base"].is_file():
                with pipe.transformer.disable_adapter():
                    gen_base = pipe(
                        prompt,
                        image=src_img,
                        width=cand_w,
                        height=cand_h,
                        output_resolution=resolution,
                        num_inference_steps=steps,
                        seed=scene_seed,
                        conditioning=cond,
                    )[0]
                gen_base.convert("RGB").save(r_paths["base"], format="JPEG", quality=92)

            if has_sft and not r_paths["flow_sft"].is_file():
                pipe.transformer.set_adapter("default")
                gen_sft = pipe(
                    prompt,
                    image=src_img,
                    width=cand_w,
                    height=cand_h,
                    output_resolution=resolution,
                    num_inference_steps=steps,
                    seed=scene_seed,
                    conditioning=cond,
                )[0]
                gen_sft.convert("RGB").save(r_paths["flow_sft"], format="JPEG", quality=92)

            if not r_paths["flow_dpo"].is_file():
                pipe.transformer.set_adapter("dpo" if has_sft else "default")
                gen_dpo = pipe(
                    prompt,
                    image=src_img,
                    width=cand_w,
                    height=cand_h,
                    output_resolution=resolution,
                    num_inference_steps=steps,
                    seed=scene_seed,
                    conditioning=cond,
                )[0]
                gen_dpo.convert("RGB").save(r_paths["flow_dpo"], format="JPEG", quality=92)

            # Re-open from saved JPEG files so cached and newly rendered checkpoints share identical encoding
            base_img = PILImage.open(r_paths["base"]).convert("RGB")
            sft_img = PILImage.open(r_paths["flow_sft"]).convert("RGB") if has_sft else None
            dpo_img = PILImage.open(r_paths["flow_dpo"]).convert("RGB")

        saved_paths: dict[str, str] = {}
        if idx < max_gallery_scenes or (scene["benchmark"] == "ood_editreward_bench" and idx % 4 == 0):
            prefix = f"scene_{idx:03d}_{scene['benchmark']}"
            gallery_items = [("source", src_img), ("base", base_img), ("flow_dpo", dpo_img)]
            if sft_img is not None:
                gallery_items.insert(2, ("flow_sft", sft_img))
            for tag, im in gallery_items:
                out_p = gallery_dir / f"{prefix}_{tag}.jpg"
                if not out_p.is_file():
                    im.convert("RGB").save(out_p, format="JPEG", quality=92)
                saved_paths[tag] = str(out_p)

        rendered.append(
            {
                **scene,
                "scene_idx": idx,
                "seed": scene_seed,
                "base_image": base_img,
                "sft_image": sft_img,
                "dpo_image": dpo_img,
                "saved_paths": saved_paths,
            }
        )
        print(f"[gen {idx + 1}/{len(scenes)}] ({scene['benchmark']}) {prompt[:72]}")

    if pipe is not None:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rendered


def _extract_subscores(judgment: PairwiseJudgment) -> dict[str, float | None]:
    """Parse optional `left_if`, `left_qa`, `right_if`, `right_qa` fields from `PairwiseJudgment.raw_text`."""
    out: dict[str, float | None] = {"left_if": None, "left_qa": None, "right_if": None, "right_qa": None}
    text = (judgment.raw_text or "").strip()
    if not text:
        return out
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return out
    try:
        payload = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError, TypeError):
        return out
    if not isinstance(payload, dict):
        return out
    for key in tuple(out):
        if payload.get(key) is not None:
            try:
                out[key] = float(payload[key])
            except (ValueError, TypeError):
                out[key] = None
    return out


def _judge_scene_six_way(
    referee: LocalVLMReferee,
    prompt: str,
    src_img: PILImage.Image,
    pairs: list[tuple[PILImage.Image, PILImage.Image]],
) -> list[PairwiseJudgment]:
    """Run all 6 fixed-shape pairwise judgments for one scene in one batched VLM generate call (with fallback)."""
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
    try:
        rendered_prompt = referee.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        src_resized = resize_max_side(src_img, referee.max_image_side)
        nested_imgs = [
            [
                src_resized,
                resize_max_side(left_im, referee.max_image_side),
                resize_max_side(right_im, referee.max_image_side),
            ]
            for left_im, right_im in pairs
        ]
        inputs = referee.processor(
            text=[rendered_prompt] * len(pairs),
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
        results: list[PairwiseJudgment] = []
        for row_idx in range(len(pairs)):
            gen_ids = out_ids[row_idx, prompt_width:]
            raw = referee.processor.decode(gen_ids, skip_special_tokens=True)
            results.append(parse_pairwise_judgment(raw))
        if len(results) == len(pairs):
            return results
    except Exception as exc:
        print(f"[batch referee fallback to sequential: {type(exc).__name__}: {exc}]")
    return [referee.judge_pairwise(prompt, src_img, left_im, right_im) for left_im, right_im in pairs]


def summarize_bidirectional_judgments(ab: PairwiseJudgment, ba: PairwiseJudgment) -> dict[str, Any]:
    """Aggregate `(A, B)` and swapped `(B, A)` `PairwiseJudgment` objects into position-debiased metrics."""
    a_win_1 = ab.parsed and ab.winner == "left"
    a_win_2 = ba.parsed and ba.winner == "right"
    b_win_1 = ab.parsed and ab.winner == "right"
    b_win_2 = ba.parsed and ba.winner == "left"

    if a_win_1 and a_win_2:
        outcome = "win"
    elif b_win_1 and b_win_2:
        outcome = "loss"
    else:
        outcome = "tie"

    def _avg(vals: list[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None]
        return round(sum(clean) / len(clean), 4) if clean else None

    sub_ab = _extract_subscores(ab)
    sub_ba = _extract_subscores(ba)

    a_score = _avg([ab.left_score, ba.right_score])
    b_score = _avg([ab.right_score, ba.left_score])
    a_if = _avg([sub_ab["left_if"], sub_ba["right_if"]])
    b_if = _avg([sub_ab["right_if"], sub_ba["left_if"]])
    a_qa = _avg([sub_ab["left_qa"], sub_ba["right_qa"]])
    b_qa = _avg([sub_ab["right_qa"], sub_ba["left_qa"]])

    return {
        "outcome": outcome,
        "order_win_points": 0.5 * (float(a_win_1) + float(a_win_2)),
        "a_score": a_score,
        "b_score": b_score,
        "score_delta": round(a_score - b_score, 4) if (a_score is not None and b_score is not None) else None,
        "a_if": a_if,
        "b_if": b_if,
        "a_qa": a_qa,
        "b_qa": b_qa,
        "evidence_ab": ab.evidence,
        "evidence_ba": ba.evidence,
    }


def _aggregate_grouped_by_prompt(scene_records: list[dict[str, Any]], mkey: str) -> dict[str, Any]:
    """Average multi-seed rollout metrics per unique `(benchmark, prompt)` scene before aggregating."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in scene_records:
        grouped[(rec["benchmark"], rec["prompt"])].append(rec[mkey])
    if not grouped:
        return {}
    collapsed: list[dict[str, Any]] = []
    for rows in grouped.values():
        pts = sum(float(r["order_win_points"]) for r in rows) / len(rows)
        wins = sum(1 for r in rows if r["outcome"] == "win")
        losses = sum(1 for r in rows if r["outcome"] == "loss")
        outcome = "win" if wins > losses else ("loss" if losses > wins else "tie")

        def _avg_field(field_name: str, _rows: list[dict[str, Any]] = rows) -> float | None:
            vals = [float(r[field_name]) for r in _rows if r.get(field_name) is not None]
            return sum(vals) / len(vals) if vals else None

        collapsed.append(
            {
                "outcome": outcome,
                "order_win_points": pts,
                "a_score": _avg_field("a_score"),
                "b_score": _avg_field("b_score"),
                "score_delta": _avg_field("score_delta"),
                "a_if": _avg_field("a_if"),
                "b_if": _avg_field("b_if"),
                "a_qa": _avg_field("a_qa"),
                "b_qa": _avg_field("b_qa"),
            }
        )
    return _aggregate_matchup(collapsed)


def _aggregate_matchup(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    wins = sum(1 for r in rows if r["outcome"] == "win")
    losses = sum(1 for r in rows if r["outcome"] == "loss")
    ties = sum(1 for r in rows if r["outcome"] == "tie")
    order_avg_wr = sum(float(r["order_win_points"]) for r in rows) / n
    decisive = wins + losses

    def _mean_key(k: str) -> float | None:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "num_scenes": n,
        "strict_wins": wins,
        "strict_ties": ties,
        "strict_losses": losses,
        "strict_win_rate": round(wins / n, 4),
        "strict_loss_rate": round(losses / n, 4),
        "non_loss_rate": round((wins + ties) / n, 4),
        "decisive_win_rate": round(wins / decisive, 4) if decisive > 0 else None,
        "order_averaged_win_rate": round(order_avg_wr, 4),
        "mean_a_score": _mean_key("a_score"),
        "mean_b_score": _mean_key("b_score"),
        "mean_score_delta": _mean_key("score_delta"),
        "mean_a_if": _mean_key("a_if"),
        "mean_b_if": _mean_key("b_if"),
        "mean_a_qa": _mean_key("a_qa"),
        "mean_b_qa": _mean_key("b_qa"),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen-Image-2.1", help="Base Qwen-Image-2.1 repo or local path.")
    parser.add_argument(
        "--sft_adapter",
        default=None,
        help="Optional comparison PEFT LoRA checkpoint directory or Hub ID; omit for 2-way Flow-DPO vs Base eval.",
    )
    parser.add_argument(
        "--dpo_adapter", required=True, help="Trained Flow-DPO PEFT LoRA checkpoint directory or Hub ID."
    )
    parser.add_argument(
        "--id_eval_dataset",
        type=str,
        default=None,
        help="Optional local EditReward save_to_disk path or public HuggingFace Hub dataset ID holding an eval split.",
    )
    parser.add_argument("--id_scenes", type=int, default=40, help="Number of in-domain held-out scenes.")
    parser.add_argument(
        "--ood_scenes", type=int, default=60, help="Number of external EditScore/EditReward-Bench scenes."
    )
    parser.add_argument(
        "--train_keys_json",
        type=Path,
        default=None,
        help="Optional JSON list of train source_keys to verify zero train/eval overlap.",
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--referee_model", default=DEFAULT_MODEL)
    parser.add_argument("--referee_adapter", default=DEFAULT_REFEREE_ADAPTER)
    parser.add_argument("--max_gallery_scenes", type=int, default=16)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    forbidden: set[str] | None = None
    if args.train_keys_json and args.train_keys_json.is_file():
        forbidden = set(json.loads(args.train_keys_json.read_text(encoding="utf-8")))

    scenes: list[dict] = []
    if args.id_eval_dataset and args.id_scenes > 0:
        id_list = load_id_eval_scenes(args.id_eval_dataset, max_scenes=args.id_scenes, forbidden_keys=forbidden)
        print(f"Loaded {len(id_list)} disjoint in-domain eval scenes from {args.id_eval_dataset}")
        scenes.extend(id_list)
    if args.ood_scenes > 0:
        ood_list = load_ood_bench_scenes(num_scenes=args.ood_scenes)
        print(f"Loaded {len(ood_list)} external OOD scenes from EditScore/EditReward-Bench")
        scenes.extend(ood_list)
    if not scenes:
        raise RuntimeError("No evaluation scenes loaded; provide --id_eval_dataset and/or --ood_scenes > 0.")

    has_sft = bool(args.sft_adapter)
    rendered = generate_all_edits(
        scenes,
        model_name_or_path=args.model,
        sft_adapter_path=args.sft_adapter,
        dpo_adapter_path=args.dpo_adapter,
        resolution=args.resolution,
        steps=args.steps,
        seed=args.seed,
        renders_dir=args.output_dir / "renders",
        gallery_dir=args.output_dir / "gallery",
        max_gallery_scenes=args.max_gallery_scenes,
    )

    referee = LocalVLMReferee(
        model_name_or_path=args.referee_model,
        adapter_path=args.referee_adapter,
    )

    active_keys = (
        ("flow_sft_vs_base", "flow_dpo_vs_base", "flow_dpo_vs_flow_sft") if has_sft else ("flow_dpo_vs_base",)
    )
    matchup_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in active_keys}
    by_benchmark: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {k: [] for k in active_keys})
    scene_records: list[dict[str, Any]] = []

    for item in rendered:
        idx = item["scene_idx"]
        prompt = item["prompt"]
        src_img = item["source_image"]
        bname = item["benchmark"]
        rec: dict[str, Any] = {
            "scene_idx": idx,
            "benchmark": bname,
            "key": item["key"],
            "task_type": item["task_type"],
            "prompt": prompt,
            "seed": item["seed"],
            "saved_paths": item["saved_paths"],
        }
        if has_sft:
            six_pairs = [
                (item["sft_image"], item["base_image"]),
                (item["base_image"], item["sft_image"]),
                (item["dpo_image"], item["base_image"]),
                (item["base_image"], item["dpo_image"]),
                (item["dpo_image"], item["sft_image"]),
                (item["sft_image"], item["dpo_image"]),
            ]
            j0, j1, j2, j3, j4, j5 = _judge_scene_six_way(referee, prompt, src_img, six_pairs)
            sft_vs_base = summarize_bidirectional_judgments(j0, j1)
            dpo_vs_base = summarize_bidirectional_judgments(j2, j3)
            dpo_vs_sft = summarize_bidirectional_judgments(j4, j5)
            for mkey, res in (
                ("flow_sft_vs_base", sft_vs_base),
                ("flow_dpo_vs_base", dpo_vs_base),
                ("flow_dpo_vs_flow_sft", dpo_vs_sft),
            ):
                matchup_rows[mkey].append(res)
                by_benchmark[bname][mkey].append(res)
                rec[mkey] = res
            print(
                f"[eval {idx + 1}/{len(rendered)}] SFTvBase={sft_vs_base['outcome']} "
                f"| DPOvBase={dpo_vs_base['outcome']} | DPOvSFT={dpo_vs_sft['outcome']}"
            )
        else:
            two_pairs = [
                (item["dpo_image"], item["base_image"]),
                (item["base_image"], item["dpo_image"]),
            ]
            j0, j1 = _judge_scene_six_way(referee, prompt, src_img, two_pairs)
            dpo_vs_base = summarize_bidirectional_judgments(j0, j1)
            matchup_rows["flow_dpo_vs_base"].append(dpo_vs_base)
            by_benchmark[bname]["flow_dpo_vs_base"].append(dpo_vs_base)
            rec["flow_dpo_vs_base"] = dpo_vs_base
            print(f"[eval {idx + 1}/{len(rendered)}] DPOvBase={dpo_vs_base['outcome']}")
        scene_records.append(rec)

    summary = {
        "model": args.model,
        "sft_adapter": args.sft_adapter,
        "dpo_adapter": args.dpo_adapter,
        "referee_model": args.referee_model,
        "referee_adapter": args.referee_adapter,
        "resolution": args.resolution,
        "steps": args.steps,
        "total_scenes": len(rendered),
        "overall": {mkey: _aggregate_matchup(rows) for mkey, rows in matchup_rows.items()},
        "by_benchmark": {
            bname: {mkey: _aggregate_matchup(rows) for mkey, rows in mdict.items()}
            for bname, mdict in by_benchmark.items()
        },
        "overall_unique_prompts": {mkey: _aggregate_grouped_by_prompt(scene_records, mkey) for mkey in matchup_rows},
        "by_benchmark_unique_prompts": {
            bname: {
                mkey: _aggregate_grouped_by_prompt([r for r in scene_records if r["benchmark"] == bname], mkey)
                for mkey in matchup_rows
            }
            for bname in by_benchmark
        },
        "scenes": scene_records,
    }
    out_json = args.output_dir / "eval_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "scenes"}, indent=2))


if __name__ == "__main__":
    main()
