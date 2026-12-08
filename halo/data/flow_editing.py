"""Latent pre-encoding, on-the-fly conditioning, and batch collators for Qwen-Image-2.1 Flow-SFT and Flow-DPO."""

import gc
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image as PILImage
from torch.utils.data import Dataset as TorchDataset

from halo.data.vlm_render import decode_image
from halo.models.qwen_image.autoencoder_qwen_image import AutoencoderKLQwenImage21, load_qwen_image_vae
from halo.models.qwen_image.pipeline_qwen_image import (
    VAE_SCALE_FACTOR,
    append_target_image_slots,
    composite_rgba_on_white,
    encode_qwen_vl_prompts,
    load_qwen_vl_conditioner,
    pack_spatial_latents,
    preprocess_rgba_for_vae,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def decode_flow_image(value: Any) -> PILImage.Image:
    """Decode a PIL image, bytes, file path, data URI, or HuggingFace ``{'bytes', 'path'}`` image struct."""
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return decode_image(value["bytes"])
        if value.get("path") is not None:
            return decode_image(str(value["path"]))
        raise ValueError("Image dictionary has neither 'bytes' nor 'path'.")
    return decode_image(value)


def decode_flow_image_list(value: Any) -> list[PILImage.Image]:
    """Normalize an optional single image or sequence of images into a ``list[PIL.Image.Image]``."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [decode_flow_image(item) for item in value if item is not None]
    return [decode_flow_image(value)]


def extract_prompt_text(raw_prompt: Any) -> str:
    """Extract plain instruction text from either a string column or a single-turn chat list."""
    if isinstance(raw_prompt, str):
        return raw_prompt
    if isinstance(raw_prompt, list):
        parts: list[str] = []
        for turn in raw_prompt:
            if not isinstance(turn, dict) or turn.get("role") == "assistant":
                continue
            content = turn.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                        parts.append(str(item["text"]))
        return "\n".join(part for part in parts if part).strip()
    raise ValueError(f"Unsupported prompt value of type {type(raw_prompt).__name__}; expected str or message list.")


def snap_resolution(resolution: int) -> int:
    """Snap pixel resolution to a positive multiple of ``2 * VAE_SCALE_FACTOR`` (32 px)."""
    multiple = VAE_SCALE_FACTOR * 2
    snapped = max(multiple, (int(resolution) // multiple) * multiple)
    return snapped


@dataclass
class EncodedFlowRow:
    """Pre-encoded tensors for one Flow-SFT or Flow-DPO training row stored on CPU."""

    prompt_embeds: torch.Tensor
    image_pad_mask: torch.Tensor
    condition_latents: torch.Tensor | None
    condition_shapes: list[tuple[int, int, int]]
    target_latents: torch.Tensor
    rejected_latents: torch.Tensor | None
    target_shape: tuple[int, int, int]


class PreencodedFlowDataset(TorchDataset):
    """In-memory ``torch.utils.data.Dataset`` of ``EncodedFlowRow`` items after frozen towers are released."""

    def __init__(self, rows: list[EncodedFlowRow]) -> None:
        self._rows = rows

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> EncodedFlowRow:
        return self._rows[index]


class FlowConditionEncoder:
    """Frozen Qwen3-VL and 64-channel RGBA VAE encoder producing ``EncodedFlowRow`` instances."""

    def __init__(
        self,
        *,
        vae: AutoencoderKLQwenImage21,
        text_encoder,
        processor,
        resolution: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.vae = vae.to(device=device, dtype=dtype)
        self.text_encoder = text_encoder.to(device=device, dtype=dtype)
        self.processor = processor
        self.resolution = snap_resolution(resolution)
        self.device = device
        self.dtype = dtype

    @classmethod
    def from_repo(
        cls,
        repo_dir: str | Path,
        *,
        resolution: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "FlowConditionEncoder":
        """Load frozen VAE and Qwen3-VL conditioner from ``repo_dir``."""
        vae = load_qwen_image_vae(repo_dir, dtype=dtype)
        text_encoder, processor = load_qwen_vl_conditioner(repo_dir, dtype=dtype)
        return cls(
            vae=vae,
            text_encoder=text_encoder,
            processor=processor,
            resolution=resolution,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def _encode_target_image(self, image: PILImage.Image) -> tuple[torch.Tensor, tuple[int, int, int]]:
        side = self.resolution
        vae_in = preprocess_rgba_for_vae(image, width=side, height=side).to(device=self.device, dtype=self.dtype)
        packed = pack_spatial_latents(self.vae.encode_normalized(vae_in))[0].cpu()
        latent_side = side // VAE_SCALE_FACTOR
        return packed, (1, latent_side, latent_side)

    @torch.no_grad()
    def encode_row(
        self,
        row: dict[str, Any],
        *,
        prompt_field: str,
        source_image_field: str | None,
        target_image_field: str,
        rejected_image_field: str | None = None,
    ) -> EncodedFlowRow:
        """Encode one raw dataset row into CPU-resident DiT conditioning and target latents."""
        if "target_latents" in row and "prompt_embeds" in row and "image_pad_mask" in row:
            target_t = torch.as_tensor(row["target_latents"], dtype=self.dtype)
            rejected_t = (
                torch.as_tensor(row["rejected_latents"], dtype=self.dtype)
                if row.get("rejected_latents") is not None
                else None
            )
            cond_t = (
                torch.as_tensor(row["condition_latents"], dtype=self.dtype)
                if row.get("condition_latents") is not None
                else None
            )
            cond_shapes = [tuple(int(x) for x in shape) for shape in (row.get("condition_shapes") or [])]
            t_shape_raw = row["target_shape"]
            target_shape = (int(t_shape_raw[0]), int(t_shape_raw[1]), int(t_shape_raw[2]))
            return EncodedFlowRow(
                prompt_embeds=torch.as_tensor(row["prompt_embeds"], dtype=self.dtype),
                image_pad_mask=torch.as_tensor(row["image_pad_mask"], dtype=torch.bool),
                condition_latents=cond_t,
                condition_shapes=cond_shapes,  # type: ignore[arg-type]
                target_latents=target_t,
                rejected_latents=rejected_t,
                target_shape=target_shape,
            )

        prompt_text = extract_prompt_text(row[prompt_field])
        source_raw = row.get(source_image_field) if source_image_field else None
        source_images = decode_flow_image_list(source_raw)

        side = self.resolution
        latent_side = side // VAE_SCALE_FACTOR
        resized_sources: list[PILImage.Image] = []
        cond_latent_parts: list[torch.Tensor] = []
        cond_shapes: list[tuple[int, int, int]] = []
        for src_img in source_images:
            rgba = src_img.convert("RGBA") if src_img.mode != "RGBA" else src_img
            resized = rgba.resize((side, side), resample=PILImage.Resampling.LANCZOS)
            resized_sources.append(composite_rgba_on_white(resized))
            vae_in = preprocess_rgba_for_vae(resized, width=side, height=side).to(device=self.device, dtype=self.dtype)
            cond_latent_parts.append(pack_spatial_latents(self.vae.encode_normalized(vae_in))[0].cpu())
            cond_shapes.append((1, latent_side, latent_side))

        prompt_embeds, _mask, image_pad_mask = encode_qwen_vl_prompts(
            self.text_encoder,
            self.processor,
            [prompt_text],
            condition_images=resized_sources if resized_sources else None,
            device=self.device,
        )
        target_img = decode_flow_image(row[target_image_field])
        target_latents, target_shape = self._encode_target_image(target_img)

        rejected_latents: torch.Tensor | None = None
        if rejected_image_field is not None:
            if row.get(rejected_image_field) is None:
                raise ValueError(
                    f"Flow-DPO row is missing {rejected_image_field!r}; every preference row needs both chosen and rejected images."
                )
            rejected_img = decode_flow_image(row[rejected_image_field])
            rejected_latents, rej_shape = self._encode_target_image(rejected_img)
            if rej_shape != target_shape:
                raise ValueError(f"Chosen latent shape {target_shape} and rejected shape {rej_shape} must match.")

        condition_latents = torch.cat(cond_latent_parts, dim=0) if cond_latent_parts else None
        return EncodedFlowRow(
            prompt_embeds=prompt_embeds[0].to(dtype=self.dtype).cpu(),
            image_pad_mask=image_pad_mask[0].cpu(),
            condition_latents=condition_latents,
            condition_shapes=cond_shapes,
            target_latents=target_latents,
            rejected_latents=rejected_latents,
            target_shape=target_shape,
        )


def dataset_has_preencoded_latents(dataset: Sequence[Any]) -> bool:
    """True when the first row already holds ``target_latents``, ``prompt_embeds``, and ``image_pad_mask``."""
    if len(dataset) == 0:
        return False
    first = dataset[0]
    return isinstance(first, dict) and all(
        key in first for key in ("target_latents", "prompt_embeds", "image_pad_mask", "target_shape")
    )


def preencode_flow_splits(
    repo_dir: str | Path,
    *,
    train_dataset,
    eval_dataset,
    prompt_field: str,
    source_image_field: str | None,
    target_image_field: str,
    rejected_image_field: str | None,
    resolution: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[PreencodedFlowDataset, PreencodedFlowDataset | None]:
    """Encode train and optional eval splits with frozen VAE + Qwen3-VL, then free both frozen towers from VRAM."""
    if dataset_has_preencoded_latents(train_dataset) and (
        eval_dataset is None or dataset_has_preencoded_latents(eval_dataset)
    ):
        if is_global_main_process():
            logger.info(
                "Dataset already holds pre-encoded flow latents and prompt embeddings; skipping frozen towers."
            )
        train_rows = [
            _row_dict_to_encoded(train_dataset[idx], dtype=dtype, require_rejected=rejected_image_field is not None)
            for idx in range(len(train_dataset))
        ]
        eval_rows = (
            [
                _row_dict_to_encoded(eval_dataset[idx], dtype=dtype, require_rejected=rejected_image_field is not None)
                for idx in range(len(eval_dataset))
            ]
            if eval_dataset is not None
            else None
        )
        return PreencodedFlowDataset(train_rows), (PreencodedFlowDataset(eval_rows) if eval_rows is not None else None)

    if is_global_main_process():
        logger.info(
            f"Pre-encoding {len(train_dataset)} train rows"
            f"{f' and {len(eval_dataset)} eval rows' if eval_dataset is not None else ''} "
            f"at {snap_resolution(resolution)}x{snap_resolution(resolution)} before loading DiT..."
        )
    encoder = FlowConditionEncoder.from_repo(repo_dir, resolution=resolution, device=device, dtype=dtype)
    try:
        train_encoded = [
            encoder.encode_row(
                train_dataset[idx],
                prompt_field=prompt_field,
                source_image_field=source_image_field,
                target_image_field=target_image_field,
                rejected_image_field=rejected_image_field,
            )
            for idx in range(len(train_dataset))
        ]
        eval_encoded = (
            [
                encoder.encode_row(
                    eval_dataset[idx],
                    prompt_field=prompt_field,
                    source_image_field=source_image_field,
                    target_image_field=target_image_field,
                    rejected_image_field=rejected_image_field,
                )
                for idx in range(len(eval_dataset))
            ]
            if eval_dataset is not None
            else None
        )
    finally:
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if is_global_main_process():
        logger.info("Released frozen Qwen3-VL and VAE after latent pre-encoding.")
    return PreencodedFlowDataset(train_encoded), (
        PreencodedFlowDataset(eval_encoded) if eval_encoded is not None else None
    )


def _row_dict_to_encoded(row: dict[str, Any], *, dtype: torch.dtype, require_rejected: bool) -> EncodedFlowRow:
    rejected = (
        torch.as_tensor(row["rejected_latents"], dtype=dtype) if row.get("rejected_latents") is not None else None
    )
    if require_rejected and rejected is None:
        raise ValueError("Pre-encoded Flow-DPO row is missing 'rejected_latents'.")
    cond = torch.as_tensor(row["condition_latents"], dtype=dtype) if row.get("condition_latents") is not None else None
    cond_shapes = [(int(s[0]), int(s[1]), int(s[2])) for s in (row.get("condition_shapes") or [])]
    t_shape = row["target_shape"]
    return EncodedFlowRow(
        prompt_embeds=torch.as_tensor(row["prompt_embeds"], dtype=dtype),
        image_pad_mask=torch.as_tensor(row["image_pad_mask"], dtype=torch.bool),
        condition_latents=cond,
        condition_shapes=cond_shapes,
        target_latents=torch.as_tensor(row["target_latents"], dtype=dtype),
        rejected_latents=rejected,
        target_shape=(int(t_shape[0]), int(t_shape[1]), int(t_shape[2])),
    )


class FlowEditingDataCollator:
    """Collate ``EncodedFlowRow`` (or raw rows via live ``FlowConditionEncoder``) for Flow-SFT or Flow-DPO."""

    def __init__(
        self,
        *,
        is_preference: bool = False,
        live_encoder: FlowConditionEncoder | None = None,
        prompt_field: str = "prompt",
        source_image_field: str | None = "source_image",
        target_image_field: str = "target_image",
        rejected_image_field: str | None = None,
    ) -> None:
        self.is_preference = is_preference
        self.live_encoder = live_encoder
        self.prompt_field = prompt_field
        self.source_image_field = source_image_field
        self.target_image_field = target_image_field
        self.rejected_image_field = rejected_image_field

    def _ensure_encoded(self, item: EncodedFlowRow | dict[str, Any]) -> EncodedFlowRow:
        if isinstance(item, EncodedFlowRow):
            return item
        if self.live_encoder is not None:
            return self.live_encoder.encode_row(
                item,
                prompt_field=self.prompt_field,
                source_image_field=self.source_image_field,
                target_image_field=self.target_image_field,
                rejected_image_field=self.rejected_image_field,
            )
        return _row_dict_to_encoded(item, dtype=torch.bfloat16, require_rejected=self.is_preference)

    def __call__(self, features: list[EncodedFlowRow | dict[str, Any]]) -> dict[str, Any]:
        rows = [self._ensure_encoded(item) for item in features]
        first_shapes = [*rows[0].condition_shapes, rows[0].target_shape]
        has_cond = rows[0].condition_latents is not None

        for idx, row in enumerate(rows[1:], start=1):
            cur_shapes = [*row.condition_shapes, row.target_shape]
            if cur_shapes != first_shapes or (row.condition_latents is not None) != has_cond:
                raise ValueError(
                    f"Micro-batch sample {idx} has image block layout {cur_shapes}, which differs from sample 0's "
                    f"{first_shapes}. QwenImage21Transformer2DModel requires one shared spatial layout per forward; "
                    f"use a fixed resolution or per_device_train_batch_size: 1 with gradient_accumulation_steps."
                )

        max_prompt_len = max(int(row.prompt_embeds.shape[0]) for row in rows)
        embed_dim = int(rows[0].prompt_embeds.shape[1])
        dtype = rows[0].prompt_embeds.dtype

        padded_embeds = torch.zeros((len(rows), max_prompt_len, embed_dim), dtype=dtype)
        prompt_valid = torch.zeros((len(rows), max_prompt_len), dtype=torch.bool)
        padded_img_masks = torch.zeros((len(rows), max_prompt_len), dtype=torch.bool)

        for idx, row in enumerate(rows):
            seq_len = int(row.prompt_embeds.shape[0])
            padded_embeds[idx, :seq_len] = row.prompt_embeds
            prompt_valid[idx, :seq_len] = True
            padded_img_masks[idx, :seq_len] = row.image_pad_mask

        for idx in range(1, len(rows)):
            if not torch.equal(padded_img_masks[idx], padded_img_masks[0]):
                raise ValueError(
                    "Micro-batch samples place condition-image vision slots at different sequence offsets. "
                    "Keep condition images at uniform count and resolution per batch, or set per_device_train_batch_size: 1."
                )

        target_latents = torch.stack([row.target_latents for row in rows], dim=0)
        full_img_mask = append_target_image_slots(padded_img_masks, int(target_latents.shape[1]))
        condition_latents = (
            torch.stack([row.condition_latents for row in rows if row.condition_latents is not None], dim=0)
            if has_cond
            else None
        )
        encoder_mask = None if bool(prompt_valid.all()) else prompt_valid
        batch: dict[str, Any] = {
            "prompt_embeds": padded_embeds,
            "prompt_embeds_mask": encoder_mask,
            "img_mask": full_img_mask,
            "condition_latents": condition_latents,
            "target_latents": target_latents,
            "img_shapes": [first_shapes for _ in rows],
        }
        if self.is_preference:
            rejected_list = [row.rejected_latents for row in rows]
            if any(item is None for item in rejected_list):
                raise ValueError("Flow-DPO collator received a row without rejected_latents.")
            batch["rejected_latents"] = torch.stack([item for item in rejected_list if item is not None], dim=0)
        return batch
