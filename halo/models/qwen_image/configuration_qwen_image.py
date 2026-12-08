"""Configuration classes for Qwen-Image-2.1 DiT, 64-channel RGBA VAE, and Euler flow-matching scheduler."""

import json
from pathlib import Path
from typing import Literal

from transformers import PretrainedConfig

DEFAULT_LATENTS_MEAN: tuple[float, ...] = (
    0.5126,
    0.7721,
    -0.0631,
    1.3506,
    -0.7855,
    -2.1025,
    -0.3458,
    1.3722,
    1.8873,
    -1.7177,
    -0.6510,
    0.2732,
    0.7562,
    -0.6163,
    -1.0277,
    3.8363,
    2.0210,
    0.0472,
    0.9320,
    2.0087,
    2.4954,
    -0.1391,
    -1.4249,
    1.8464,
    -0.5236,
    1.2826,
    3.7046,
    -1.3035,
    2.7286,
    -1.4518,
    -1.9036,
    -1.9955,
    -0.0342,
    -1.0265,
    -0.7636,
    3.0555,
    0.0746,
    -3.0751,
    -0.1076,
    1.7376,
    -1.0914,
    -1.9435,
    -0.2784,
    -1.3680,
    0.4809,
    -0.4433,
    0.3764,
    0.5729,
    -2.0595,
    1.0960,
    -1.3260,
    -2.0211,
    -5.0179,
    0.5275,
    4.0162,
    1.8505,
    0.3026,
    1.9373,
    1.4937,
    0.2632,
    0.5547,
    -1.7121,
    -0.1562,
    0.0304,
)

DEFAULT_LATENTS_STD: tuple[float, ...] = (
    3.2001,
    3.2936,
    3.4321,
    3.0091,
    3.1061,
    4.0379,
    4.0705,
    3.7910,
    3.0785,
    3.6500,
    3.9308,
    3.0904,
    2.8778,
    3.7675,
    3.7320,
    5.0756,
    3.2864,
    4.0397,
    3.1317,
    4.0443,
    2.9249,
    3.9454,
    3.0988,
    4.2489,
    3.4896,
    3.8513,
    3.9323,
    3.4719,
    3.7498,
    4.2830,
    3.5694,
    4.2467,
    3.9037,
    3.2947,
    5.0770,
    3.5075,
    3.2700,
    3.4767,
    2.8063,
    5.1125,
    3.5327,
    4.7833,
    3.1286,
    4.1819,
    3.8527,
    3.8312,
    3.5605,
    4.3875,
    3.9624,
    4.0168,
    3.5643,
    4.0550,
    5.5614,
    4.2963,
    4.4080,
    3.4959,
    3.8747,
    3.7608,
    3.5735,
    3.1490,
    3.7662,
    3.6746,
    3.4563,
    3.8161,
)


class QwenImage21Config(PretrainedConfig):
    """Configuration for ``QwenImage21Transformer2DModel``, compatible with both Diffusers and Transformers."""

    model_type = "qwen_image_21"
    base_model_tp_plan = {
        "transformer_blocks.*.attn.to_q": "colwise",
        "transformer_blocks.*.attn.to_k": "colwise",
        "transformer_blocks.*.attn.to_v": "colwise",
        "transformer_blocks.*.attn.to_out.0": "rowwise",
        "transformer_blocks.*.img_mlp.proj": "colwise",
        "transformer_blocks.*.img_mlp.gate_layer": "colwise",
        "transformer_blocks.*.img_mlp.out": "rowwise",
    }

    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        out_channels: int | None = 64,
        num_layers: int = 32,
        attention_head_dim: int = 128,
        num_attention_heads: int = 32,
        context_in_dim: int = 4096,
        mlp_ratio: int = 3,
        axes_dims_rope: tuple[int, int, int] | list[int] = (16, 56, 56),
        eps: float = 1e-6,
        causal_condition: bool = True,
        max_position_embeddings: int = 32768,
        **kwargs,
    ):
        kwargs.pop("_class_name", None)
        kwargs.pop("_diffusers_version", None)
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.num_layers = num_layers
        self.num_hidden_layers = num_layers
        self.attention_head_dim = attention_head_dim
        self.head_dim = attention_head_dim
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_attention_heads
        self.hidden_size = num_attention_heads * attention_head_dim
        self.intermediate_size = self.hidden_size * mlp_ratio
        self.context_in_dim = context_in_dim
        self.mlp_ratio = mlp_ratio
        self.axes_dims_rope = list(axes_dims_rope)
        self.eps = eps
        self.causal_condition = causal_condition
        self.max_position_embeddings = max_position_embeddings

    @classmethod
    def from_json_path(cls, path: str | Path) -> "QwenImage21Config":
        """Load a Diffusers or Transformers ``config.json`` file into ``QwenImage21Config``."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)


class QwenImage21VAEConfig(PretrainedConfig):
    """Configuration for ``AutoencoderKLQwenImage21``."""

    model_type = "qwen_image_21_vae"

    def __init__(
        self,
        base_dim: int = 96,
        decoder_base_dim: int | None = 144,
        z_dim: int = 64,
        dim_mult: tuple[int, ...] | list[int] = (1, 2, 4, 8, 8),
        num_res_blocks: int = 2,
        attn_scales: tuple[float, ...] | list[float] = (),
        temperal_downsample: tuple[bool, ...] | list[bool] = (False, True, True, True),
        dropout: float = 0.0,
        latents_mean: tuple[float, ...] | list[float] = DEFAULT_LATENTS_MEAN,
        latents_std: tuple[float, ...] | list[float] = DEFAULT_LATENTS_STD,
        is_residual: bool = True,
        in_channels: int = 4,
        out_channels: int = 4,
        patch_size: int | None = None,
        scale_factor_temporal: int | None = 8,
        scale_factor_spatial: int | None = 16,
        **kwargs,
    ):
        kwargs.pop("_class_name", None)
        kwargs.pop("_diffusers_version", None)
        super().__init__(**kwargs)
        self.base_dim = base_dim
        self.decoder_base_dim = decoder_base_dim if decoder_base_dim is not None else base_dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_downsample = list(temperal_downsample)
        self.dropout = dropout
        self.latents_mean = list(latents_mean)
        self.latents_std = list(latents_std)
        self.is_residual = is_residual
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.scale_factor_temporal = scale_factor_temporal
        self.scale_factor_spatial = scale_factor_spatial

    @classmethod
    def from_json_path(cls, path: str | Path) -> "QwenImage21VAEConfig":
        """Load a Diffusers ``vae/config.json`` file into ``QwenImage21VAEConfig``."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)


class FlowMatchSchedulerConfig:
    """Configuration values for ``FlowMatchEulerDiscreteScheduler``."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
        use_dynamic_shifting: bool = True,
        base_shift: float = 0.5,
        max_shift: float = 0.9,
        base_image_seq_len: int = 256,
        max_image_seq_len: int = 8192,
        invert_sigmas: bool = False,
        shift_terminal: float | None = 0.02,
        time_shift_type: Literal["exponential", "linear"] = "exponential",
        stochastic_sampling: bool = False,
        **kwargs,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.use_dynamic_shifting = use_dynamic_shifting
        self.base_shift = base_shift
        self.max_shift = max_shift
        self.base_image_seq_len = base_image_seq_len
        self.max_image_seq_len = max_image_seq_len
        self.invert_sigmas = invert_sigmas
        self.shift_terminal = shift_terminal
        self.time_shift_type = time_shift_type
        self.stochastic_sampling = stochastic_sampling

    @classmethod
    def from_json_path(cls, path: str | Path) -> "FlowMatchSchedulerConfig":
        """Load a Diffusers ``scheduler/scheduler_config.json`` file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)
