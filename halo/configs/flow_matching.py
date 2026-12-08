"""Configuration dataclasses for Flow-Matching SFT and Flow-DPO training on Qwen-Image-2.1."""

from dataclasses import dataclass, field
from typing import ClassVar, Literal

from transformers import TrainingArguments

from halo.config_validation import ValidatedConfig, require_finite, require_int
from halo.configs.script_arguments import CommonScriptArguments, DatasetNumProcArguments


@dataclass
class FlowSFTScriptArguments(CommonScriptArguments):
    """Dataset and conditioning arguments for ``scripts/training/flow_sft.py``."""

    PROJECT_NAME: ClassVar[str] = "flow-sft"

    prompt_field: str = field(
        default="prompt",
        metadata={"help": "Dataset column holding the edit instruction or generation prompt (str or message list)."},
    )
    source_image_field: str | None = field(
        default="source_image",
        metadata={
            "help": "Dataset column holding the input reference image(s) for editing; set null for pure text-to-image."
        },
    )
    target_image_field: str = field(
        default="target_image",
        metadata={"help": "Dataset column holding the target ground-truth or winning edited image."},
    )
    resolution: int = field(
        default=512,
        metadata={"help": "Square pixel resolution (snapped to a multiple of 32) for VAE and condition encoding."},
    )
    cache_latents: bool = field(
        default=True,
        metadata={
            "help": "Pre-encode frozen Qwen3-VL prompt states and 64-channel VAE latents once before loading the DiT, "
            "freeing both frozen towers during optimization."
        },
    )
    init_adapter_path: str | None = field(
        default=None,
        metadata={
            "help": "Optional PEFT LoRA checkpoint directory or Hub ID merged into the base DiT before wrapping the "
            "new trainable adapter."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        require_int(type(self).__name__, ge=32, resolution=self.resolution)


@dataclass
class FlowDPOScriptArguments(CommonScriptArguments):
    """Dataset and conditioning arguments for ``scripts/training/preference/flow_dpo.py``."""

    PROJECT_NAME: ClassVar[str] = "flow-dpo"

    prompt_field: str = field(
        default="prompt",
        metadata={"help": "Dataset column holding the edit instruction or generation prompt (str or message list)."},
    )
    source_image_field: str | None = field(
        default="source_image",
        metadata={
            "help": "Dataset column holding the input reference image(s) for editing; set null for pure text-to-image."
        },
    )
    chosen_image_field: str = field(
        default="chosen_image",
        metadata={"help": "Dataset column holding the preferred (referee-winning) edited image."},
    )
    rejected_image_field: str = field(
        default="rejected_image",
        metadata={"help": "Dataset column holding the dispreferred (referee-losing) edited image."},
    )
    resolution: int = field(
        default=512,
        metadata={"help": "Square pixel resolution (snapped to a multiple of 32) for VAE and condition encoding."},
    )
    cache_latents: bool = field(
        default=True,
        metadata={
            "help": "Pre-encode frozen Qwen3-VL prompt states and 64-channel VAE latents once before loading the DiT, "
            "freeing both frozen towers during optimization."
        },
    )
    init_adapter_path: str | None = field(
        default=None,
        metadata={
            "help": "Optional PEFT LoRA checkpoint directory or Hub ID merged into the base DiT before wrapping the "
            "new trainable adapter."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        require_int(type(self).__name__, ge=32, resolution=self.resolution)


@dataclass
class FlowMatchingSFTConfig(DatasetNumProcArguments, ValidatedConfig, TrainingArguments):
    """Training arguments for Flow-Matching velocity-MSE SFT on ``QwenImage21Transformer2DModel``."""

    remove_unused_columns: bool = field(
        default=False,
        metadata={"help": "Keep custom latent and conditioning columns passed to FlowEditingDataCollator."},
    )
    gradient_checkpointing: bool = field(
        default=True,
        metadata={"help": "Enable per-block gradient checkpointing across the 32 DiT layers."},
    )
    weighting_scheme: Literal["logit_normal", "uniform"] = field(
        default="logit_normal",
        metadata={"help": "Continuous flow timestep distribution before dynamic resolution shifting."},
    )
    logit_mean: float = field(
        default=0.0,
        metadata={"help": "Mean of the normal draw passed through sigmoid under weighting_scheme='logit_normal'."},
    )
    logit_std: float = field(
        default=1.0,
        metadata={"help": "Std of the normal draw passed through sigmoid under weighting_scheme='logit_normal'."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(owner, logit_mean=self.logit_mean)
        require_finite(owner, gt=0.0, logit_std=self.logit_std)


@dataclass
class FlowDPOConfig(FlowMatchingSFTConfig):
    """Training arguments for Flow-DPO preference optimization on ``QwenImage21Transformer2DModel``."""

    beta: float = field(
        default=500.0,
        metadata={
            "help": "Inverse-temperature scale multiplying the chosen-vs-rejected velocity MSE advantage over the "
            "frozen reference policy."
        },
    )
    sft_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Optional non-negative weight adding chosen-sample flow-matching MSE to the Flow-DPO loss."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(owner, gt=0.0, beta=self.beta)
        require_finite(owner, ge=0.0, sft_loss_weight=self.sft_loss_weight)
