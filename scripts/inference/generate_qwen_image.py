#!/usr/bin/env python3
"""Generate or edit images with Qwen-Image-2.1 (and optional Halo LoRA adapters), including Best-of-N candidate dumps."""

import argparse
import io
import json
import logging
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from PIL import Image as PILImage

from halo.data.flow_editing import decode_flow_image
from halo.models.qwen_image.pipeline_qwen_image import (
    VAE_SCALE_FACTOR,
    QwenImage21Pipeline,
    resolve_image_dimensions,
)

logger = logging.getLogger(__name__)


def _image_to_jpeg_bytes(image: PILImage.Image, quality: int = 95) -> dict[str, bytes | None]:
    buf = io.BytesIO()
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    rgb.save(buf, format="JPEG", quality=quality)
    return {"bytes": buf.getvalue(), "path": None}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen-Image-2.1", help="Hub ID or local directory of Qwen-Image-2.1.")
    parser.add_argument("--revision", default=None, help="Optional Hub revision SHA.")
    parser.add_argument("--adapter_path", default=None, help="Optional Halo PEFT LoRA checkpoint directory or Hub ID.")
    parser.add_argument("--prompt", default=None, help="Single prompt for standalone generation or editing.")
    parser.add_argument("--image", default=None, help="Optional input image path for single-image editing.")
    parser.add_argument(
        "--output", default=None, help="Output PNG/JPEG path for single-image mode, or directory for dataset mode."
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional HuggingFace dataset ID or save_to_disk path for batch candidate generation.",
    )
    parser.add_argument("--split", default="train", help="Dataset split to read in batch mode.")
    parser.add_argument("--max_rows", type=int, default=None, help="Optional cap on dataset rows processed.")
    parser.add_argument("--prompt_field", default="prompt", help="Prompt column name in batch dataset mode.")
    parser.add_argument("--source_image_field", default="source_image", help="Source image column name in batch mode.")
    parser.add_argument("--num_candidates", type=int, default=1, help="Number of candidate edits sampled per prompt.")
    parser.add_argument(
        "--resolution", type=int, default=512, help="Target generation side resolution (multiple of 32)."
    )
    parser.add_argument("--steps", type=int, default=28, help="Number of Euler flow denoising steps.")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Execution device.")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16", help="Inference dtype.")
    return parser


def _resolve_dtype(name: str, device: str) -> torch.dtype:
    if device == "cpu" and name in ("bf16", "fp16"):
        return torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def _run_single(pipe: QwenImage21Pipeline, args: argparse.Namespace) -> None:
    if not args.prompt or not args.output:
        raise ValueError("Single-image mode requires both --prompt and --output.")
    src_img = PILImage.open(args.image) if args.image else None
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.num_candidates == 1:
        result = pipe(
            args.prompt,
            image=src_img,
            output_resolution=args.resolution,
            num_inference_steps=args.steps,
            seed=args.seed,
        )[0]
        result.save(out_path)
        print(f"Saved generated image to {out_path}")
        return

    for idx in range(args.num_candidates):
        cand_seed = args.seed + idx
        result = pipe(
            args.prompt,
            image=src_img,
            output_resolution=args.resolution,
            num_inference_steps=args.steps,
            seed=cand_seed,
        )[0]
        cand_path = out_path.with_name(f"{out_path.stem}_cand{idx}_seed{cand_seed}{out_path.suffix or '.png'}")
        result.save(cand_path)
        print(f"Saved candidate {idx} to {cand_path}")


def _run_batch(pipe: QwenImage21Pipeline, args: argparse.Namespace) -> None:
    if not args.output:
        raise ValueError("Batch dataset mode requires --output pointing to a destination directory.")
    ds_path = Path(args.dataset)
    if ds_path.exists():
        loaded = load_from_disk(str(ds_path))
        split_ds = loaded[args.split] if isinstance(loaded, DatasetDict) else loaded
    else:
        split_ds = load_dataset(args.dataset, split=args.split)

    total = min(len(split_ds), args.max_rows) if args.max_rows is not None else len(split_ds)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for row_idx in range(total):
        row = split_ds[row_idx]
        prompt = str(row[args.prompt_field])
        src_raw = row.get(args.source_image_field) if args.source_image_field else None
        src_pil = decode_flow_image(src_raw) if src_raw is not None else None
        multiple = VAE_SCALE_FACTOR * 2
        if src_pil is not None:
            cand_w, cand_h = resolve_image_dimensions(
                args.resolution * args.resolution, src_pil.size[0] / src_pil.size[1]
            )
        else:
            cand_w = cand_h = args.resolution
        cand_w = (cand_w // multiple) * multiple
        cand_h = (cand_h // multiple) * multiple
        shared_cond = pipe.encode_conditions(
            prompt,
            condition_images=[src_pil] if src_pil is not None else None,
            output_resolution=args.resolution,
            fixed_width=cand_w if src_pil is not None else None,
            fixed_height=cand_h if src_pil is not None else None,
        )
        candidates = []
        seeds = []
        for cand_idx in range(args.num_candidates):
            cand_seed = args.seed + row_idx * 100 + cand_idx
            edited = pipe(
                prompt,
                image=src_pil,
                width=cand_w,
                height=cand_h,
                output_resolution=args.resolution,
                num_inference_steps=args.steps,
                seed=cand_seed,
                conditioning=shared_cond,
            )[0]
            candidates.append(_image_to_jpeg_bytes(edited))
            seeds.append(cand_seed)

        record = {
            "row_index": row_idx,
            "prompt": prompt,
            "source_image": _image_to_jpeg_bytes(src_pil) if src_pil is not None else None,
            "candidates": candidates,
            "seeds": seeds,
        }
        records.append(record)
        print(f"[{row_idx + 1}/{total}] Generated {args.num_candidates} candidate(s)")

    Dataset.from_list(records).save_to_disk(str(out_dir / "candidates_dataset"))
    meta = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "num_rows": total,
        "num_candidates": args.num_candidates,
        "resolution": args.resolution,
        "steps": args.steps,
        "seed": args.seed,
    }
    (out_dir / "generation_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {total} rows x {args.num_candidates} candidates to {out_dir / 'candidates_dataset'}")


def main() -> None:
    args = build_arg_parser().parse_args()
    dtype = _resolve_dtype(args.dtype, args.device)
    pipe = QwenImage21Pipeline.from_pretrained(
        args.model,
        adapter_path=args.adapter_path,
        revision=args.revision,
        dtype=dtype,
        device=args.device,
    )
    if args.dataset:
        _run_batch(pipe, args)
    else:
        _run_single(pipe, args)


if __name__ == "__main__":
    main()
