"""End-to-end pure-PyTorch conditioning, latent packing, and Euler sampling pipeline for Qwen-Image-2.1."""

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from PIL import Image as PILImage
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file
from transformers import AutoModelForImageTextToText, AutoProcessor, PreTrainedModel

from halo.models.qwen_image.autoencoder_qwen_image import AutoencoderKLQwenImage21, load_qwen_image_vae
from halo.models.qwen_image.modeling_qwen_image import (
    QwenImage21KVCache,
    QwenImage21Transformer2DModel,
    load_qwen_image_transformer,
)
from halo.models.qwen_image.scheduler_qwen_image import (
    FlowMatchEulerDiscreteScheduler,
    load_qwen_image_scheduler,
    resolve_flow_shift,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

VAE_SCALE_FACTOR = 16
QWEN_IMAGE_SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
PROMPT_TEMPLATE_T2I = (
    f"<|im_start|>system\n{QWEN_IMAGE_SYSTEM_PROMPT}<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
PROMPT_TEMPLATE_TI2I = (
    f"<|im_start|>system\n{QWEN_IMAGE_SYSTEM_PROMPT}<|im_end|>\n"
    "<|im_start|>user\n{images}{prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


@dataclass
class QwenImageConditioning:
    """Encoded prompt and condition-image tensors consumed by ``QwenImage21Transformer2DModel``."""

    prompt_embeds: torch.Tensor
    prompt_embeds_mask: torch.Tensor | None
    image_pad_mask: torch.Tensor
    condition_latents: torch.Tensor | None
    condition_shapes: list[tuple[int, int, int]]


def resolve_qwen_image_repo(model_name_or_path: str, *, revision: str | None = None) -> Path:
    """Resolve a local Qwen-Image-2.1 directory or download all pipeline subfolders from HuggingFace Hub."""
    local = Path(model_name_or_path)
    if local.is_dir():
        return local
    downloaded = snapshot_download(repo_id=model_name_or_path, revision=revision)
    return Path(downloaded)


def resolve_image_dimensions(target_area: int, aspect_ratio: float) -> tuple[int, int]:
    """Compute ``(width, height)`` rounded to multiples of ``2 * VAE_SCALE_FACTOR`` (32 px)."""
    width = math.sqrt(target_area * aspect_ratio)
    height = width / aspect_ratio
    multiple = VAE_SCALE_FACTOR * 2
    rounded_w = max(multiple, round(width / multiple) * multiple)
    rounded_h = max(multiple, round(height / multiple) * multiple)
    return int(rounded_w), int(rounded_h)


def composite_rgba_on_white(image: PILImage.Image) -> PILImage.Image:
    """Flatten RGBA onto white RGB as expected by the Qwen3-VL vision encoder."""
    if image.mode == "RGBA":
        background = PILImage.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.getchannel("A"))
        return background
    return image.convert("RGB")


def preprocess_rgba_for_vae(image: PILImage.Image, *, width: int, height: int) -> torch.Tensor:
    """Resize ``image`` to ``(width, height)`` RGBA and map pixels to ``[1, 4, 1, H, W]`` in ``[-1, 1]``."""
    rgba = image.convert("RGBA") if image.mode != "RGBA" else image
    if rgba.size != (width, height):
        rgba = rgba.resize((width, height), resample=PILImage.Resampling.LANCZOS)
    arr = np.asarray(rgba, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).contiguous()
    return tensor


def postprocess_vae_to_pil(decoded: torch.Tensor, *, keep_alpha: bool = False) -> list[PILImage.Image]:
    """Convert ``[B, C, H, W]`` decoded VAE outputs in ``[-1, 1]`` into ``PIL.Image`` objects."""
    pixels = ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    pixels_np = pixels.permute(0, 2, 3, 1).cpu().numpy()
    results: list[PILImage.Image] = []
    for sample in pixels_np:
        if sample.shape[-1] == 4 and not keep_alpha:
            rgba = PILImage.fromarray(sample, mode="RGBA")
            results.append(composite_rgba_on_white(rgba))
        elif sample.shape[-1] == 4:
            results.append(PILImage.fromarray(sample, mode="RGBA"))
        else:
            results.append(PILImage.fromarray(sample[..., :3], mode="RGB"))
    return results


def pack_spatial_latents(latents_5d: torch.Tensor) -> torch.Tensor:
    """Flatten ``[B, C, 1, H_lat, W_lat]`` latents into ``[B, H_lat * W_lat, C]``."""
    batch, channels, _, height, width = latents_5d.shape
    return latents_5d.reshape(batch, channels, height * width).transpose(1, 2).contiguous()


def unpack_spatial_latents(packed: torch.Tensor, *, height_px: int, width_px: int) -> torch.Tensor:
    """Unflatten ``[B, H_lat * W_lat, C]`` latents into ``[B, C, 1, H_lat, W_lat]``."""
    batch, _, channels = packed.shape
    latent_h = 2 * (int(height_px) // (VAE_SCALE_FACTOR * 2))
    latent_w = 2 * (int(width_px) // (VAE_SCALE_FACTOR * 2))
    return packed.transpose(1, 2).reshape(batch, channels, 1, latent_h, latent_w).contiguous()


def append_target_image_slots(image_pad_mask: torch.Tensor, target_latent_tokens: int) -> torch.Tensor:
    """Append ``target_latent_tokens // 4`` ``True`` vision slots for the target image to ``image_pad_mask``."""
    slots = target_latent_tokens // 4
    return torch.cat(
        [image_pad_mask.bool(), image_pad_mask.new_ones((image_pad_mask.shape[0], slots), dtype=torch.bool)], dim=1
    )


def _resolve_system_drop_tokens(processor) -> int:
    """Count leading system-message tokens stripped from Qwen3-VL outputs."""
    sys_message = [{"role": "system", "content": [{"type": "text", "text": QWEN_IMAGE_SYSTEM_PROMPT}]}]
    if hasattr(processor, "apply_chat_template"):
        tokenized = processor.apply_chat_template(sys_message, tokenize=True, return_dict=False)
        first = tokenized[0] if isinstance(tokenized, list) and isinstance(tokenized[0], list) else tokenized
        return len(first)
    return 0


def _resolve_image_pad_token_id(processor) -> int:
    tokenizer = getattr(processor, "tokenizer", processor)
    encoded = tokenizer.encode("<|image_pad|>", add_special_tokens=False)
    return int(encoded[0])


@torch.no_grad()
def encode_qwen_vl_prompts(
    text_encoder: PreTrainedModel,
    processor,
    prompts: list[str],
    *,
    condition_images: list[PILImage.Image] | None = None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Encode prompts (plus shared condition images, if any) with Qwen3-VL using its pre-final-RMSNorm states."""
    clean_prompts = [text if text else " " for text in prompts]
    is_t2i = not condition_images

    if is_t2i:
        rendered = [PROMPT_TEMPLATE_T2I.format(text) for text in clean_prompts]
        flat_rgb_images: list[PILImage.Image] = []
    else:
        assert condition_images is not None
        placeholders = " ".join(
            f"<image{idx}><|vision_start|><|image_pad|><|vision_end|>" for idx in range(1, len(condition_images) + 1)
        )
        rendered = [PROMPT_TEMPLATE_TI2I.format(images=placeholders, prompt=text) for text in clean_prompts]
        rgb_set = [composite_rgba_on_white(img) for img in condition_images]
        flat_rgb_images = [img for _ in clean_prompts for img in rgb_set]

    proc_kwargs: dict[str, object] = {
        "text": rendered,
        "padding": True,
        "padding_side": "left",
        "return_tensors": "pt",
    }
    if not is_t2i:
        proc_kwargs["images"] = flat_rgb_images

    model_inputs = processor(**proc_kwargs).to(device)
    forward_kwargs: dict[str, object] = {
        "input_ids": model_inputs["input_ids"],
        "attention_mask": model_inputs["attention_mask"],
        "output_hidden_states": True,
    }
    if not is_t2i and "pixel_values" in model_inputs:
        forward_kwargs["pixel_values"] = model_inputs["pixel_values"]
        if "image_grid_thw" in model_inputs:
            forward_kwargs["image_grid_thw"] = model_inputs["image_grid_thw"]
    if "mm_token_type_ids" in model_inputs:
        forward_kwargs["mm_token_type_ids"] = model_inputs["mm_token_type_ids"]

    # Transformers >= 5.0 ties hidden_states[-1] to post-norm last_hidden_state; Qwen-Image-2.1 expects pre-norm.
    inner_root = getattr(text_encoder, "model", text_encoder)
    text_trunk = getattr(inner_root, "language_model", inner_root)
    final_norm = getattr(text_trunk, "norm", None)
    handle = final_norm.register_forward_hook(lambda _mod, args, _out: args[0]) if final_norm is not None else None
    try:
        outputs = text_encoder(**forward_kwargs)
    finally:
        if handle is not None:
            handle.remove()

    hidden_states = outputs.hidden_states[-1]
    attn_mask = model_inputs["attention_mask"].bool()
    input_ids = model_inputs["input_ids"]
    drop_idx = _resolve_system_drop_tokens(processor)
    img_token_id = _resolve_image_pad_token_id(processor)

    split_states: list[torch.Tensor] = []
    split_img_masks: list[torch.Tensor] = []
    for row_states, row_ids, row_valid in zip(hidden_states, input_ids, attn_mask, strict=True):
        valid_states = row_states[row_valid][drop_idx:]
        valid_ids = row_ids[row_valid][drop_idx:]
        split_states.append(valid_states)
        split_img_masks.append(valid_ids == img_token_id)

    max_len = max(item.size(0) for item in split_states)
    padded_embeds = torch.stack(
        [torch.cat([item, item.new_zeros((max_len - item.size(0), item.size(1)))], dim=0) for item in split_states],
        dim=0,
    )
    valid_masks = torch.stack(
        [
            torch.cat(
                [
                    torch.ones(item.size(0), dtype=torch.bool, device=item.device),
                    torch.zeros(max_len - item.size(0), dtype=torch.bool, device=item.device),
                ],
                dim=0,
            )
            for item in split_states
        ],
        dim=0,
    )
    padded_img_masks = torch.stack(
        [
            torch.cat([item, torch.zeros(max_len - item.size(0), dtype=torch.bool, device=item.device)], dim=0)
            for item in split_img_masks
        ],
        dim=0,
    )
    returned_mask = None if bool(valid_masks.all()) else valid_masks
    return padded_embeds, returned_mask, padded_img_masks


def load_qwen_vl_conditioner(
    repo_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[PreTrainedModel, object]:
    """Load the frozen Qwen3-VL text-and-vision encoder and processor from ``repo_dir``."""
    root = Path(repo_dir)
    proc_dir = root / "processor" if (root / "processor").is_dir() else root
    enc_dir = root / "text_encoder" if (root / "text_encoder").is_dir() else root
    processor = AutoProcessor.from_pretrained(str(proc_dir))
    text_encoder = AutoModelForImageTextToText.from_pretrained(
        str(enc_dir),
        dtype=dtype,
        attn_implementation="sdpa",
    )
    text_encoder.eval()
    text_encoder.requires_grad_(False)
    return text_encoder, processor


def _split_adapter_paths(adapter_path: str | Path | Sequence[str | Path] | None) -> list[str]:
    """Normalize a single path, comma-separated path string, or sequence of paths into ordered adapter paths."""
    if adapter_path is None:
        return []
    if isinstance(adapter_path, Path):
        return [str(adapter_path)]
    if isinstance(adapter_path, str):
        return [part.strip() for part in adapter_path.split(",") if part.strip()]
    return [str(item).strip() for item in adapter_path if str(item).strip()]


def merge_lora_into_transformer(
    transformer: QwenImage21Transformer2DModel,
    adapter_path: str | Path | Sequence[str | Path],
) -> QwenImage21Transformer2DModel:
    """Fold one or more PEFT LoRA adapters into ``transformer`` weights in place and return the plain DiT module."""
    current: QwenImage21Transformer2DModel = transformer
    for path_str in _split_adapter_paths(adapter_path):
        wrapped = PeftModel.from_pretrained(current, path_str, is_trainable=False)
        current = wrapped.merge_and_unload()
        if is_global_main_process():
            logger.info(f"Merged initial Qwen-Image-2.1 LoRA adapter from {path_str} into base DiT")
    return current


def compose_peft_lora_adapters(
    first_adapter_dir: str | Path,
    second_adapter_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """Exactly compose two sequential LoRA adapters (``W_0 + dW_1 + dW_2``) into one standalone rank-``(r_1 + r_2)`` PEFT directory."""
    dir_1 = Path(first_adapter_dir)
    dir_2 = Path(second_adapter_dir)
    cfg_1 = json.loads((dir_1 / "adapter_config.json").read_text(encoding="utf-8"))
    cfg_2 = json.loads((dir_2 / "adapter_config.json").read_text(encoding="utf-8"))

    if cfg_1.get("use_dora") or cfg_2.get("use_dora") or cfg_1.get("use_rslora") or cfg_2.get("use_rslora"):
        raise ValueError("compose_peft_lora_adapters supports standard additive LoRA adapters only.")

    r_1 = int(cfg_1["r"])
    r_2 = int(cfg_2["r"])
    scale_1 = float(cfg_1["lora_alpha"]) / float(r_1)
    scale_2 = float(cfg_2["lora_alpha"]) / float(r_2)

    r_out = r_1 + r_2
    alpha_out = float(r_out) * scale_1
    scale_out = alpha_out / float(r_out)

    weights_1 = load_safetensors_file(str(dir_1 / "adapter_model.safetensors"))
    weights_2 = load_safetensors_file(str(dir_2 / "adapter_model.safetensors"))
    all_keys = sorted(set(weights_1) | set(weights_2))

    composed: dict[str, torch.Tensor] = {}
    for key in all_keys:
        t1 = weights_1.get(key)
        t2 = weights_2.get(key)
        if ".lora_A." in key:
            if t1 is not None and t2 is not None:
                composed[key] = torch.cat([t1, t2.to(dtype=t1.dtype)], dim=0).contiguous()
            elif t1 is not None:
                pad = torch.zeros((r_2, t1.shape[1]), dtype=t1.dtype)
                composed[key] = torch.cat([t1, pad], dim=0).contiguous()
            else:
                assert t2 is not None
                pad = torch.zeros((r_1, t2.shape[1]), dtype=t2.dtype)
                composed[key] = torch.cat([pad, t2], dim=0).contiguous()
        elif ".lora_B." in key:
            b1 = (
                (t1.float() * (scale_1 / scale_out)).to(dtype=t1.dtype)
                if t1 is not None
                else torch.zeros((t2.shape[0], r_1), dtype=t2.dtype)  # type: ignore[union-attr]
            )
            b2 = (
                (t2.float() * (scale_2 / scale_out)).to(dtype=b1.dtype)
                if t2 is not None
                else torch.zeros((b1.shape[0], r_2), dtype=b1.dtype)
            )
            composed[key] = torch.cat([b1, b2], dim=1).contiguous()
        else:
            raise ValueError(f"Unsupported non-LoRA adapter tensor key {key!r} during adapter composition.")

    merged_cfg = dict(cfg_1)
    targets_1 = cfg_1.get("target_modules")
    targets_2 = cfg_2.get("target_modules")
    if isinstance(targets_1, list) and isinstance(targets_2, list):
        merged_cfg["target_modules"] = sorted(set(targets_1) | set(targets_2))
    merged_cfg["r"] = r_out
    merged_cfg["lora_alpha"] = int(alpha_out) if alpha_out.is_integer() else alpha_out

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    save_safetensors_file(composed, str(dest / "adapter_model.safetensors"))
    (dest / "adapter_config.json").write_text(json.dumps(merged_cfg, indent=2), encoding="utf-8")
    return dest


class QwenImage21Pipeline:
    """Pure-PyTorch text-to-image and image-editing inference pipeline for Qwen-Image-2.1 (and LoRA adapters)."""

    def __init__(
        self,
        *,
        transformer: QwenImage21Transformer2DModel | PeftModel,
        vae: AutoencoderKLQwenImage21,
        text_encoder: PreTrainedModel,
        processor,
        scheduler: FlowMatchEulerDiscreteScheduler,
        sample_sigmas: list[float] | None = None,
    ) -> None:
        self.transformer = transformer
        self.vae = vae
        self.text_encoder = text_encoder
        self.processor = processor
        self.scheduler = scheduler
        self.sample_sigmas = sample_sigmas

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        adapter_path: str | Path | Sequence[str | Path] | None = None,
        revision: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
    ) -> "QwenImage21Pipeline":
        """Load all Qwen-Image-2.1 components (and optional Halo PEFT LoRA adapter(s)) onto ``device``."""
        repo_dir = resolve_qwen_image_repo(model_name_or_path, revision=revision)
        sample_sigmas: list[float] | None = None
        index_file = repo_dir / "model_index.json"
        if index_file.is_file():
            raw_index = json.loads(index_file.read_text(encoding="utf-8"))
            if isinstance(raw_index.get("sample_sigmas"), list):
                sample_sigmas = [float(val) for val in raw_index["sample_sigmas"]]

        transformer: QwenImage21Transformer2DModel | PeftModel = load_qwen_image_transformer(repo_dir, dtype=dtype)
        adapters = _split_adapter_paths(adapter_path)
        if len(adapters) > 1:
            transformer = merge_lora_into_transformer(transformer, adapters[:-1])
        if adapters:
            transformer = PeftModel.from_pretrained(transformer, adapters[-1], is_trainable=False)
            if is_global_main_process():
                logger.info(f"Loaded Qwen-Image-2.1 LoRA adapter from {adapters[-1]}")
        transformer.eval()
        transformer = transformer.to(device)

        vae = load_qwen_image_vae(repo_dir, dtype=dtype).to(device)
        text_encoder, processor = load_qwen_vl_conditioner(repo_dir, dtype=dtype)
        text_encoder = text_encoder.to(device)
        scheduler = load_qwen_image_scheduler(repo_dir)
        return cls(
            transformer=transformer,
            vae=vae,
            text_encoder=text_encoder,
            processor=processor,
            scheduler=scheduler,
            sample_sigmas=sample_sigmas,
        )

    @torch.no_grad()
    def encode_conditions(
        self,
        prompt: str,
        *,
        condition_images: list[PILImage.Image] | None = None,
        output_resolution: int = 512,
        fixed_width: int | None = None,
        fixed_height: int | None = None,
    ) -> QwenImageConditioning:
        """Encode one prompt and its optional condition images into DiT conditioning tensors and packed VAE latents."""
        device = next(self.vae.parameters()).device
        dtype = next(self.vae.parameters()).dtype

        resized_conditions: list[PILImage.Image] = []
        packed_cond_latents: list[torch.Tensor] = []
        cond_shapes: list[tuple[int, int, int]] = []

        if condition_images:
            for img in condition_images:
                rgba = img.convert("RGBA") if img.mode != "RGBA" else img
                if fixed_width is not None and fixed_height is not None:
                    cond_w, cond_h = fixed_width, fixed_height
                else:
                    cond_w, cond_h = resolve_image_dimensions(
                        output_resolution * output_resolution, rgba.size[0] / rgba.size[1]
                    )
                resized = rgba.resize((cond_w, cond_h), resample=PILImage.Resampling.LANCZOS)
                resized_conditions.append(resized)
                vae_input = preprocess_rgba_for_vae(resized, width=cond_w, height=cond_h).to(
                    device=device, dtype=dtype
                )
                encoded = self.vae.encode_normalized(vae_input)
                packed_cond_latents.append(pack_spatial_latents(encoded))
                cond_shapes.append((1, cond_h // VAE_SCALE_FACTOR, cond_w // VAE_SCALE_FACTOR))

        prompt_embeds, prompt_mask, image_pad_mask = encode_qwen_vl_prompts(
            self.text_encoder,
            self.processor,
            [prompt],
            condition_images=resized_conditions if resized_conditions else None,
            device=device,
        )
        condition_latents = torch.cat(packed_cond_latents, dim=1) if packed_cond_latents else None
        return QwenImageConditioning(
            prompt_embeds=prompt_embeds.to(dtype=dtype),
            prompt_embeds_mask=prompt_mask,
            image_pad_mask=image_pad_mask,
            condition_latents=condition_latents,
            condition_shapes=cond_shapes,
        )

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        *,
        image: PILImage.Image | list[PILImage.Image] | None = None,
        width: int | None = None,
        height: int | None = None,
        output_resolution: int = 512,
        num_inference_steps: int = 28,
        sigmas: list[float] | None = None,
        seed: int | None = None,
        seeds: Sequence[int] | None = None,
        use_kv_cache: bool = True,
        keep_alpha: bool = False,
        conditioning: QwenImageConditioning | None = None,
    ) -> list[PILImage.Image]:
        """Generate or edit image(s) for ``prompt`` (and optional reference ``image`` / batched ``seeds``)."""
        if seed is not None and seeds is not None:
            raise ValueError("Pass either seed or seeds to QwenImage21Pipeline.__call__, not both.")
        device = next(self.transformer.parameters()).device
        dtype = next(self.transformer.parameters()).dtype

        cond_list: list[PILImage.Image] | None = None
        if image is not None:
            cond_list = image if isinstance(image, list) else [image]
            auto_w, auto_h = resolve_image_dimensions(
                output_resolution * output_resolution, cond_list[-1].size[0] / cond_list[-1].size[1]
            )
            width = width or auto_w
            height = height or auto_h
        width = width or output_resolution
        height = height or output_resolution
        multiple = VAE_SCALE_FACTOR * 2
        width = (width // multiple) * multiple
        height = (height // multiple) * multiple

        cond = (
            conditioning
            if conditioning is not None
            else self.encode_conditions(
                prompt,
                condition_images=cond_list,
                output_resolution=output_resolution,
                fixed_width=width if cond_list and len(cond_list) == 1 else None,
                fixed_height=height if cond_list and len(cond_list) == 1 else None,
            )
        )

        latent_h = height // VAE_SCALE_FACTOR
        latent_w = width // VAE_SCALE_FACTOR
        in_channels = int(self.transformer.config.in_channels)
        if seeds is not None:
            seed_list = [int(s) for s in seeds]
            if not seed_list:
                raise ValueError("seeds must contain at least one integer seed.")
            latents = torch.cat(
                [
                    torch.randn(
                        (1, latent_h * latent_w, in_channels),
                        generator=torch.Generator(device=device).manual_seed(s),
                        device=device,
                        dtype=dtype,
                    )
                    for s in seed_list
                ],
                dim=0,
            )
            generator = None
        else:
            generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
            latents = torch.randn(
                (1, latent_h * latent_w, in_channels),
                generator=generator,
                device=device,
                dtype=dtype,
            )
        batch_size = int(latents.shape[0])

        img_shapes = [[*cond.condition_shapes, (1, latent_h, latent_w)]] * batch_size
        full_img_mask = append_target_image_slots(cond.image_pad_mask, latents.shape[1]).expand(batch_size, -1)
        cond_latents = (
            cond.condition_latents.expand(batch_size, -1, -1) if cond.condition_latents is not None else None
        )
        prompt_embeds = cond.prompt_embeds.expand(batch_size, -1, -1)
        prompt_mask = cond.prompt_embeds_mask.expand(batch_size, -1) if cond.prompt_embeds_mask is not None else None

        active_sigmas = sigmas if sigmas is not None else self.sample_sigmas
        if active_sigmas is None:
            active_sigmas = np.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps).tolist()
        mu = resolve_flow_shift(
            latents.shape[1],
            base_seq_len=self.scheduler.config.base_image_seq_len,
            max_seq_len=self.scheduler.config.max_image_seq_len,
            base_shift=self.scheduler.config.base_shift,
            max_shift=self.scheduler.config.max_shift,
        )
        self.scheduler.set_timesteps(
            len(active_sigmas),
            device=device,
            sigmas=active_sigmas,
            mu=mu,
        )

        cache_enabled = use_kv_cache and bool(self.transformer.config.causal_condition)
        num_layers = int(self.transformer.config.num_layers)
        kv_cache = QwenImage21KVCache(num_layers) if cache_enabled else None

        self.scheduler.set_begin_index(0)
        for step_idx, t in enumerate(self.scheduler.timesteps):
            kv_mode = "extract" if (cache_enabled and step_idx == 0) else ("cached" if cache_enabled else None)
            model_input = torch.cat([cond_latents, latents], dim=1) if cond_latents is not None else latents
            t_batch = t.expand(batch_size).to(dtype)
            pred = self.transformer(
                hidden_states=model_input,
                encoder_hidden_states=prompt_embeds,
                timestep=t_batch / 1000.0,
                img_shapes=img_shapes,
                img_mask=full_img_mask,
                encoder_hidden_states_mask=prompt_mask,
                kv_cache=kv_cache,
                kv_cache_mode=kv_mode,
                return_dict=True,
            ).sample
            assert pred is not None
            velocity = pred[:, -latents.shape[1] :]
            latents = self.scheduler.step(velocity, t, latents, generator=generator, return_dict=False)[0]

        unpacked = unpack_spatial_latents(latents, height_px=height, width_px=width).to(dtype)
        decoded = torch.cat([self.vae.decode_normalized(unpacked[i : i + 1]) for i in range(batch_size)], dim=0)
        return postprocess_vae_to_pil(decoded, keep_alpha=keep_alpha)
