"""Pure-PyTorch Qwen-Image-2.1 single-stream block-causal Diffusion Transformer on ``transformers.PreTrainedModel``."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import PreTrainedModel
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.utils import ModelOutput

from halo.models.qwen_image.configuration_qwen_image import QwenImage21Config

_IMG_TOKENS_PER_SLOT = 4


@dataclass
class QwenImage21Output(ModelOutput):
    """Output of ``QwenImage21Transformer2DModel`` holding optional ``loss`` and predicted velocity ``sample``."""

    loss: torch.Tensor | None = None
    sample: torch.Tensor | None = None


class QwenImage21KVLayerCache:
    """Per-layer KV cache for text and condition-image prefix tokens."""

    def __init__(self) -> None:
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def store(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Record post-RoPE prefix K and V tensors."""
        self.k = k
        self.v = v

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return stored prefix K and V tensors or raise when unpopulated."""
        if self.k is None or self.v is None:
            raise RuntimeError("QwenImage21KVLayerCache was read before prefill populated it.")
        return self.k, self.v


class QwenImage21KVCache:
    """Prefix KV cache across all blocks of ``QwenImage21Transformer2DModel``."""

    def __init__(self, num_layers: int) -> None:
        self.layer_caches = [QwenImage21KVLayerCache() for _ in range(num_layers)]

    def get_layer(self, layer_idx: int) -> QwenImage21KVLayerCache:
        """Return the cache slot for ``layer_idx``."""
        return self.layer_caches[layer_idx]


def apply_qwen_image_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply complex rotary embeddings ``[S, D//2]`` to query or key tensor ``[B, S, H, D]``."""
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    rotated = torch.view_as_real(x_complex * freqs_cis.unsqueeze(1)).flatten(3)
    return rotated.type_as(x)


def _run_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run PyTorch SDPA on ``[B, S, H, D]`` inputs and return ``[B, S, H, D]``."""
    out = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=False,
    )
    return out.transpose(1, 2)


class QwenImage21RMSNorm(nn.Module):
    """Standard fp32 RMSNorm matching Diffusers ``RMSNorm`` weight layout (``weight``)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        normed = hidden_states.to(torch.float32) * torch.rsqrt(variance + self.eps)
        return normed.to(input_dtype) * self.weight.to(input_dtype)


class QwenImage21ZeroCenterRMSNorm(nn.Module):
    """Zero-centered fp32 RMSNorm whose effective scale is ``weight + 1``."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        fp32_states = hidden_states.float()
        rrms = torch.rsqrt(torch.mean(fp32_states**2, dim=-1, keepdim=True) + self.eps)
        return (fp32_states * rrms * (self.weight.float() + 1.0)).to(input_dtype)


class QwenImage21TemporalTimesteps(nn.Module):
    """Sinusoidal timestep projection without persistent or meta-fragile buffers."""

    def __init__(self, timestep_dim: int = 256, max_period: int = 10000, time_factor: float = 1000.0) -> None:
        super().__init__()
        self.timestep_dim = timestep_dim
        self.max_period = max_period
        self.time_factor = time_factor

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        half = self.timestep_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(0, half, dtype=torch.float32, device=timestep.device) / half
        )
        scaled = self.time_factor * timestep.float()
        args = scaled[:, None] * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.timestep_dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(timestep.dtype)


class QwenImage21TimestepMLP(nn.Module):
    """Two-layer bias-free MLP matching Diffusers ``TimestepEmbedding(..., sample_proj_bias=False)``."""

    def __init__(self, in_channels: int, time_embed_dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=False)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=False)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(sample)))


class QwenImage21TimestepProjEmbeddings(nn.Module):
    """Sinusoidal timestep encoding followed by ``QwenImage21TimestepMLP``."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.time_proj = QwenImage21TemporalTimesteps(timestep_dim=256)
        self.timestep_embedder = QwenImage21TimestepMLP(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timestep: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        timesteps_proj = self.time_proj(timestep)
        return self.timestep_embedder(timesteps_proj.to(dtype=hidden_states.dtype))


class QwenImage21TextProjection(nn.Module):
    """Zero-centered RMSNorm and two-layer GELU projection mapping Qwen3-VL hidden states into DiT width."""

    def __init__(self, context_in_dim: int, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.text_norm = QwenImage21ZeroCenterRMSNorm(context_in_dim, eps=eps)
        self.in_layer = nn.Linear(context_in_dim, hidden_size, bias=False)
        self.act = nn.GELU(approximate="tanh")
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.text_norm(hidden_states)
        hidden_states = self.in_layer(hidden_states)
        hidden_states = self.act(hidden_states)
        return self.out_layer(hidden_states)


class QwenImage21SwiGLUFeedForward(nn.Module):
    """Bias-free SwiGLU feed-forward block matching ``img_mlp.{proj,gate_layer,out}``."""

    def __init__(self, hidden_size: int, mlp_hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.out = nn.Linear(mlp_hidden_size, hidden_size, bias=False)
        self.gate_layer = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.activation_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.out(self.activation_fn(self.gate_layer(hidden_states)) * self.proj(hidden_states))


def _select_modulation_rows(params: torch.Tensor, target_token_mask: torch.Tensor | None) -> torch.Tensor:
    """Broadcast sample modulation rows over sequence tokens, routing condition tokens to the trailing ``t=0`` row."""
    if target_token_mask is None:
        return params.unsqueeze(1)
    real, zero = params[:-1].unsqueeze(1), params[-1:].unsqueeze(0)
    return torch.where(target_token_mask.view(1, -1, 1), real, zero)


class QwenImage21AdaLayerNormContinuous(nn.Module):
    """Scale-only final adaptive LayerNorm."""

    def __init__(self, embedding_dim: int, conditioning_embedding_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_embedding_dim, embedding_dim, bias=False)
        self.norm = nn.LayerNorm(embedding_dim, eps, elementwise_affine=False, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning_embedding: torch.Tensor,
        target_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scale = self.linear(self.silu(conditioning_embedding).to(hidden_states.dtype))
        scale = _select_modulation_rows(scale, target_token_mask)
        return self.norm(hidden_states) * (1.0 + scale)


def _prefix_segments(image_ids: torch.Tensor, prefix_len: int) -> list[tuple[int, int, bool]]:
    """Split ``[0, prefix_len)`` into ``(start, end, is_text)`` spans of equal ``image_ids``."""
    prefix_ids = image_ids[:prefix_len].tolist()
    segments: list[tuple[int, int, bool]] = []
    start = 0
    for index in range(1, prefix_len + 1):
        if index == prefix_len or prefix_ids[index] != prefix_ids[start]:
            segments.append((start, index, prefix_ids[start] < 0))
            start = index
    return segments


class QwenImage21Attention(nn.Module):
    """Block-causal multi-head self-attention with Q/K RMSNorm, 3-axis mRoPE, and prefix KV caching."""

    def __init__(self, dim: int, heads: int, dim_head: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = heads * dim_head
        self.use_bias = False

        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, dim, bias=False), nn.Dropout(0.0)])
        self.norm_q = QwenImage21RMSNorm(dim_head, eps=eps)
        self.norm_k = QwenImage21RMSNorm(dim_head, eps=eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: torch.Tensor | None = None,
        layer_cache: QwenImage21KVLayerCache | None = None,
        kv_cache_mode: str | None = None,
        cache_write_slice: slice | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query = self.to_q(hidden_states).unflatten(-1, (-1, self.dim_head))
        key = self.to_k(hidden_states).unflatten(-1, (-1, self.dim_head))
        value = self.to_v(hidden_states).unflatten(-1, (-1, self.dim_head))

        query = self.norm_q(query).to(value.dtype)
        key = self.norm_k(key).to(value.dtype)

        if rotary_emb is not None:
            query = apply_qwen_image_rotary_emb(query, rotary_emb)
            key = apply_qwen_image_rotary_emb(key, rotary_emb)

        if layer_cache is not None:
            if kv_cache_mode == "extract" and cache_write_slice is not None:
                layer_cache.store(key[:, cache_write_slice].clone(), value[:, cache_write_slice].clone())
            elif kv_cache_mode == "cached":
                cached_k, cached_v = layer_cache.get()
                key = torch.cat([cached_k, key], dim=1)
                value = torch.cat([cached_v, value], dim=1)

        seq_len_q = query.shape[1]
        if segments is None:
            out = _run_sdpa(query, key, value, attn_mask=attention_mask)
        else:
            prefix_len = segments[-1][1] if segments else 0
            outputs: list[torch.Tensor] = []
            for start, end, is_text in segments:
                seg_mask: torch.Tensor | None = None
                if is_text:
                    seg_len = end - start
                    seg_mask = torch.cat(
                        [
                            torch.ones(seg_len, start, dtype=torch.bool, device=query.device),
                            torch.tril(torch.ones(seg_len, seg_len, dtype=torch.bool, device=query.device)),
                        ],
                        dim=1,
                    )[None, None]
                if key_valid is not None:
                    seg_key_valid = key_valid[:, None, None, :end]
                    seg_mask = seg_key_valid if seg_mask is None else (seg_mask & seg_key_valid)
                outputs.append(_run_sdpa(query[:, start:end], key[:, :end], value[:, :end], attn_mask=seg_mask))
            target_mask = None if key_valid is None else key_valid[:, None, None, :]
            outputs.append(_run_sdpa(query[:, prefix_len:], key, value, attn_mask=target_mask))
            out = torch.cat(outputs, dim=1)

        out = out[:, :seq_len_q].flatten(2, 3).type_as(query)
        out = self.to_out[0](out)
        return self.to_out[1](out)


class QwenImage21TransformerBlock(GradientCheckpointingLayer):
    """Single-stream Qwen-Image-2.1 DiT block compatible with Halo FSDP2 and reentrant gradient checkpointing."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: int = 3,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = QwenImage21Attention(dim=dim, heads=num_attention_heads, dim_head=attention_head_dim, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = QwenImage21SwiGLUFeedForward(hidden_size=dim, mlp_hidden_size=dim * mlp_ratio)

    def _modulate(
        self,
        hidden_states: torch.Tensor,
        mod_params: torch.Tensor,
        target_token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale, gate = mod_params.chunk(2, dim=-1)
        scale = _select_modulation_rows(scale, target_token_mask)
        gate = _select_modulation_rows(gate, target_token_mask)
        return hidden_states * (1.0 + scale), gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        rotary_emb: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        target_token_mask: torch.Tensor | None = None,
        layer_cache: QwenImage21KVLayerCache | None = None,
        kv_cache_mode: str | None = None,
        cache_write_slice: slice | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mod1, mod2 = modulation.chunk(2, dim=-1)
        img_modulated, img_gate1 = self._modulate(self.img_norm1(hidden_states), mod1, target_token_mask)
        attn_output = self.attn(
            img_modulated,
            attention_mask=attention_mask,
            rotary_emb=rotary_emb,
            layer_cache=layer_cache,
            kv_cache_mode=kv_cache_mode,
            cache_write_slice=cache_write_slice,
            segments=segments,
            key_valid=key_valid,
        )
        hidden_states = hidden_states + img_gate1.tanh() * attn_output

        img_modulated2, img_gate2 = self._modulate(self.img_norm2(hidden_states), mod2, target_token_mask)
        hidden_states = hidden_states + img_gate2.tanh() * self.img_mlp(img_modulated2)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        return hidden_states


class QwenImage21Rope(nn.Module):
    """3-axis (frame, height, width) complex rotary embedding over joint text and image tokens."""

    def __init__(self, theta: int, axes_dim: list[int]) -> None:
        super().__init__()
        self.theta = theta
        self.axes_dim = list(axes_dim)
        self._device_tables: dict[torch.device, list[torch.Tensor]] = {}

    def _axis_table(self, index: torch.Tensor, dim: int) -> torch.Tensor:
        inv_freq = 1.0 / torch.pow(
            self.theta, torch.arange(0, dim, 2, dtype=torch.float32, device=index.device).div(dim)
        )
        freqs = torch.outer(index.to(torch.float32), inv_freq)
        return torch.polar(torch.ones_like(freqs), freqs)

    def _tables_for_device(self, device: torch.device) -> list[torch.Tensor]:
        cached = self._device_tables.get(device)
        if cached is not None:
            return cached
        pos_index = torch.arange(8192, device=device)
        neg_index = torch.arange(1024, device=device).flip(0) * -1 - 1
        tables = [
            torch.cat([self._axis_table(pos_index, dim), self._axis_table(neg_index, dim)], dim=0)
            for dim in self.axes_dim
        ]
        if device.type != "meta":
            self._device_tables[device] = tables
        return tables

    def forward(
        self, img_shapes: list[tuple[int, int, int]], image_pad_mask: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        tables = self._tables_for_device(device)
        frame_index: list[int] = []
        image_height_index: list[int] = []
        image_width_index: list[int] = []
        cursor, position = 0, 0
        total_len = int(image_pad_mask.shape[-1])
        is_image_token = image_pad_mask.tolist()

        for _, height, width in img_shapes:
            block_start = is_image_token.index(True, cursor)
            text_len = block_start - cursor
            frame_index.extend(range(position, position + text_len))
            position += text_len

            cursor = block_start + height * width
            frame_index.extend([position] * (height * width))
            position += max(height, width)

            image_height_index.extend([h for h in range(-(height - height // 2), height // 2) for _ in range(width)])
            image_width_index.extend([w for _ in range(height) for w in range(-(width - width // 2), width // 2)])

        if cursor < total_len:
            frame_index.extend(range(position, position + total_len - cursor))

        frame_tensor = torch.tensor(frame_index, dtype=torch.long, device=device)
        height_tensor = frame_tensor.clone()
        width_tensor = frame_tensor.clone()
        height_tensor[image_pad_mask] = torch.tensor(image_height_index, dtype=torch.long, device=device)
        width_tensor[image_pad_mask] = torch.tensor(image_width_index, dtype=torch.long, device=device)
        return torch.cat([tables[0][frame_tensor], tables[1][height_tensor], tables[2][width_tensor]], dim=-1)


class QwenImage21Transformer2DModel(PreTrainedModel):
    """Single-stream block-causal DiT for Qwen-Image-2.1 wrapped as a ``transformers.PreTrainedModel``."""

    config_class = QwenImage21Config
    main_input_name = "hidden_states"
    supports_gradient_checkpointing = True
    _supports_gradient_checkpointing = True
    _no_split_modules = ["QwenImage21TransformerBlock"]

    def __init__(self, config: QwenImage21Config) -> None:
        super().__init__(config)
        self.out_channels = config.out_channels or config.in_channels
        self.inner_dim = config.num_attention_heads * config.attention_head_dim

        self.pos_embed = QwenImage21Rope(theta=10000, axes_dim=list(config.axes_dims_rope))
        self.time_text_embed = QwenImage21TimestepProjEmbeddings(embedding_dim=self.inner_dim)
        self.txt_in = QwenImage21TextProjection(config.context_in_dim, self.inner_dim, eps=config.eps)
        self.img_in = nn.Linear(config.in_channels * config.patch_size * config.patch_size, self.inner_dim, bias=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(self.inner_dim, 4 * self.inner_dim, bias=False))

        self.transformer_blocks = nn.ModuleList(
            [
                QwenImage21TransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=config.num_attention_heads,
                    attention_head_dim=config.attention_head_dim,
                    mlp_ratio=config.mlp_ratio,
                    eps=config.eps,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.norm_out = QwenImage21AdaLayerNormContinuous(self.inner_dim, self.inner_dim, eps=config.eps)
        self.proj_out = nn.Linear(
            self.inner_dim, config.patch_size * config.patch_size * self.out_channels, bias=False
        )
        self.gradient_checkpointing = False
        self.post_init()

    @property
    def layers(self) -> nn.ModuleList:
        """Expose ``transformer_blocks`` to Halo FSDP2 per-layer sharding without registering duplicate parameters."""
        return self.transformer_blocks

    def get_input_embeddings(self) -> nn.Module:
        """Return ``img_in`` so ``enable_input_require_grads`` marks patch embeddings trainable-input for checkpointing."""
        return self.img_in

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, QwenImage21ZeroCenterRMSNorm):
            nn.init.zeros_(module.weight)
        elif isinstance(module, QwenImage21RMSNorm):
            nn.init.ones_(module.weight)

    @staticmethod
    def build_token_metadata(
        image_pad_mask: torch.Tensor, img_shapes: list[tuple[int, int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(image_ids, target_token_mask)`` over the joint text and image sequence."""
        image_positions = image_pad_mask.nonzero(as_tuple=True)[0]
        block_lengths = [math.prod(shape) for shape in img_shapes]
        if sum(block_lengths) != image_positions.numel():
            raise ValueError(
                f"img_shapes accounts for {sum(block_lengths)} image tokens, whereas image_pad_mask marks "
                f"{image_positions.numel()}."
            )

        image_ids = torch.full_like(image_pad_mask, -1, dtype=torch.long)
        block_ids = torch.tensor(
            [block for block, length in enumerate(block_lengths) for _ in range(length)],
            dtype=torch.long,
            device=image_pad_mask.device,
        )
        image_ids[image_positions] = block_ids

        target_token_mask = torch.zeros_like(image_pad_mask, dtype=torch.bool)
        target_token_mask[image_positions[-block_lengths[-1] :]] = True
        return image_ids, target_token_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
        img_mask: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        target_velocity: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        kv_cache: QwenImage21KVCache | None = None,
        kv_cache_mode: str | None = None,
        return_dict: bool = True,
    ) -> QwenImage21Output | tuple[torch.Tensor, ...]:
        batch_size = hidden_states.shape[0]
        if kv_cache is not None and not self.config.causal_condition:
            raise ValueError("kv_cache requires causal_condition=True on QwenImage21Config.")
        if kv_cache is not None and kv_cache_mode not in ("extract", "cached"):
            raise ValueError(
                f"kv_cache_mode must be 'extract' or 'cached' when kv_cache is set, got {kv_cache_mode!r}."
            )
        if kv_cache is None and kv_cache_mode is not None:
            raise ValueError(f"kv_cache_mode={kv_cache_mode!r} requires a QwenImage21KVCache instance.")

        hidden_states = self.img_in(hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        img_mask_bool = img_mask.bool()
        repeats = torch.where(img_mask_bool[0], _IMG_TOKENS_PER_SLOT, 1)
        image_pad_mask = torch.repeat_interleave(img_mask_bool[0], repeats)

        target_tokens = math.prod(img_shapes[0][-1])
        joint_hidden_states = torch.cat(
            [
                encoder_hidden_states,
                encoder_hidden_states.new_zeros(batch_size, target_tokens // 4, encoder_hidden_states.shape[2]),
            ],
            dim=1,
        )
        joint_hidden_states = joint_hidden_states.repeat_interleave(repeats, dim=1)
        joint_hidden_states[:, image_pad_mask] = hidden_states

        rotary_emb = self.pos_embed(img_shapes[0], image_pad_mask, device=hidden_states.device)
        image_ids, target_token_mask = self.build_token_metadata(image_pad_mask, img_shapes[0])

        timestep = timestep.to(hidden_states.dtype)
        if self.config.causal_condition:
            timestep = torch.cat([timestep, timestep.new_zeros(1)], dim=0)
            modulation_mask: torch.Tensor | None = target_token_mask
        else:
            modulation_mask = None
        temb = self.time_text_embed(timestep, hidden_states)
        modulation = self.modulation(temb)

        joint_key_valid: torch.Tensor | None = None
        if encoder_hidden_states_mask is not None and not bool(encoder_hidden_states_mask.bool().all()):
            joint_key_valid = torch.ones(
                batch_size, image_pad_mask.shape[0], dtype=torch.bool, device=hidden_states.device
            )
            text_positions = (~image_pad_mask).nonzero(as_tuple=True)[0]
            vlm_text_positions = ~img_mask_bool[0][: encoder_hidden_states_mask.shape[1]]
            joint_key_valid[:, text_positions] = encoder_hidden_states_mask.bool()[:, vlm_text_positions]

        prefix_len = int((~target_token_mask).sum().item())
        if kv_cache_mode == "cached":
            joint_hidden_states = joint_hidden_states[:, prefix_len:]
            rotary_emb = rotary_emb[prefix_len:]
            if modulation_mask is not None:
                modulation_mask = modulation_mask[prefix_len:]
            attention_mask = None if joint_key_valid is None else joint_key_valid[:, None, None, :]
            cache_write_slice = None
            block_segments, block_key_valid = None, None
        else:
            attention_mask = None
            block_segments = _prefix_segments(image_ids, prefix_len)
            cache_write_slice = slice(0, prefix_len) if kv_cache_mode == "extract" else None
            block_key_valid = joint_key_valid

        for index_block, block in enumerate(self.transformer_blocks):
            layer_cache = kv_cache.get_layer(index_block) if kv_cache is not None else None
            joint_hidden_states = block(
                joint_hidden_states,
                modulation,
                rotary_emb,
                attention_mask,
                modulation_mask,
                layer_cache,
                kv_cache_mode,
                cache_write_slice,
                block_segments,
                block_key_valid,
            )

        joint_hidden_states = self.norm_out(joint_hidden_states, temb, modulation_mask)
        output = self.proj_out(joint_hidden_states)

        loss: torch.Tensor | None = None
        if target_velocity is not None:
            predicted_target = output[:, -target_tokens:]
            loss = F.mse_loss(predicted_target.float(), target_velocity.float(), reduction="mean")

        if not return_dict:
            return (loss, output) if loss is not None else (output,)
        return QwenImage21Output(loss=loss, sample=output)


def _load_safetensors_directory(folder: Path) -> dict[str, torch.Tensor]:
    """Read either sharded ``*.safetensors.index.json`` or single-file ``*.safetensors`` weights from ``folder``."""
    for index_name in ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"):
        index_path = folder / index_name
        if index_path.is_file():
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            shards = sorted(set(payload["weight_map"].values()))
            merged: dict[str, torch.Tensor] = {}
            for shard in shards:
                merged.update(load_file(str(folder / shard), device="cpu"))
            return merged
    for single_name in ("diffusion_pytorch_model.safetensors", "model.safetensors"):
        single_path = folder / single_name
        if single_path.is_file():
            return load_file(str(single_path), device="cpu")
    raise FileNotFoundError(f"No safetensors weights found in {folder}.")


def load_qwen_image_transformer(
    repo_or_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> QwenImage21Transformer2DModel:
    """Load ``QwenImage21Transformer2DModel`` from either a Diffusers pipeline directory or a standalone save."""
    root = Path(repo_or_dir)
    transformer_dir = root / "transformer" if (root / "transformer" / "config.json").is_file() else root
    config = QwenImage21Config.from_json_path(transformer_dir / "config.json")
    with torch.device("meta"):
        model = QwenImage21Transformer2DModel(config)
    state_dict = _load_safetensors_directory(transformer_dir)
    cast_state = {
        key: tensor.to(dtype=dtype) if tensor.is_floating_point() else tensor for key, tensor in state_dict.items()
    }
    missing, unexpected = model.load_state_dict(cast_state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(
            f"QwenImage21Transformer2DModel weight mismatch from {transformer_dir}: "
            f"missing={missing}, unexpected={unexpected}"
        )
    return model
