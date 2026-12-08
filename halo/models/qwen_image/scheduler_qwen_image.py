"""Euler discrete flow-matching scheduler and logit-normal training sigma sampling for Qwen-Image-2.1."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from halo.models.qwen_image.configuration_qwen_image import FlowMatchSchedulerConfig


@dataclass
class FlowMatchSchedulerOutput:
    """Single Euler step output carrying ``prev_sample``."""

    prev_sample: torch.Tensor


def resolve_flow_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 8192,
    base_shift: float = 0.5,
    max_shift: float = 0.9,
) -> float:
    """Linearly interpolate the dynamic flow shift ``mu`` from latent sequence length."""
    slope = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    intercept = base_shift - slope * base_seq_len
    return image_seq_len * slope + intercept


def apply_flow_time_shift(
    sigmas: torch.Tensor,
    *,
    mu: float,
    shift_type: str = "exponential",
) -> torch.Tensor:
    """Apply exponential or linear resolution-dependent shifting to sigmas in ``(0, 1)``."""
    clamped = sigmas.clamp(min=1e-6, max=1.0 - 1e-6)
    ratio = 1.0 / clamped - 1.0
    if shift_type == "exponential":
        exp_mu = math.exp(mu)
        shifted = exp_mu / (exp_mu + ratio)
    elif shift_type == "linear":
        shifted = mu / (mu + ratio)
    else:
        raise ValueError(f"Unsupported flow time_shift_type={shift_type!r}; expected 'exponential' or 'linear'.")
    return torch.where(
        sigmas <= 0.0, torch.zeros_like(shifted), torch.where(sigmas >= 1.0, torch.ones_like(shifted), shifted)
    )


def sample_flow_sigmas(
    batch_size: int,
    *,
    image_seq_len: int,
    device: torch.device,
    weighting_scheme: str = "logit_normal",
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    scheduler_config: FlowMatchSchedulerConfig | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample continuous training noise levels ``sigma`` in ``(0, 1)`` with dynamic resolution shifting."""
    if weighting_scheme == "logit_normal":
        normal = torch.randn((batch_size,), generator=generator, device=device, dtype=torch.float32)
        raw_sigmas = torch.sigmoid(logit_mean + logit_std * normal)
    elif weighting_scheme == "uniform":
        raw_sigmas = torch.rand((batch_size,), generator=generator, device=device, dtype=torch.float32)
    else:
        raise ValueError(
            f"Unsupported flow weighting_scheme={weighting_scheme!r}; expected 'logit_normal' or 'uniform'."
        )

    raw_sigmas = raw_sigmas.clamp(min=1e-4, max=1.0 - 1e-4)
    cfg = scheduler_config or FlowMatchSchedulerConfig()
    if cfg.use_dynamic_shifting:
        mu = resolve_flow_shift(
            image_seq_len,
            base_seq_len=cfg.base_image_seq_len,
            max_seq_len=cfg.max_image_seq_len,
            base_shift=cfg.base_shift,
            max_shift=cfg.max_shift,
        )
        return apply_flow_time_shift(raw_sigmas, mu=mu, shift_type=cfg.time_shift_type)
    if cfg.shift != 1.0:
        return cfg.shift * raw_sigmas / (1.0 + (cfg.shift - 1.0) * raw_sigmas)
    return raw_sigmas


class FlowMatchEulerDiscreteScheduler:
    """Pure-PyTorch port of Diffusers' ``FlowMatchEulerDiscreteScheduler`` for Qwen-Image-2.1."""

    order = 1

    def __init__(self, config: FlowMatchSchedulerConfig | None = None):
        self.config = config or FlowMatchSchedulerConfig()
        timesteps = np.linspace(1, self.config.num_train_timesteps, self.config.num_train_timesteps, dtype=np.float32)[
            ::-1
        ].copy()
        sigmas = torch.from_numpy(timesteps) / self.config.num_train_timesteps
        if not self.config.use_dynamic_shifting:
            shift = self.config.shift
            sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
        self.timesteps = sigmas * self.config.num_train_timesteps
        self.sigmas = sigmas
        self.sigma_min = float(self.sigmas[-1].item())
        self.sigma_max = float(self.sigmas[0].item())
        self.num_inference_steps: int | None = None
        self._step_index: int | None = None
        self._begin_index: int | None = None

    @property
    def step_index(self) -> int | None:
        """Current step cursor within ``sigmas``."""
        return self._step_index

    @property
    def begin_index(self) -> int | None:
        """Initial step index set before a denoising loop."""
        return self._begin_index

    def set_begin_index(self, begin_index: int = 0) -> None:
        """Pin the starting step index before a denoising loop."""
        self._begin_index = begin_index

    def _stretch_to_terminal(self, sigmas: torch.Tensor) -> torch.Tensor:
        one_minus_z = 1.0 - sigmas
        scale_factor = one_minus_z[-1] / (1.0 - float(self.config.shift_terminal))
        return 1.0 - (one_minus_z / scale_factor)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        *,
        device: str | torch.device | None = None,
        sigmas: list[float] | np.ndarray | None = None,
        mu: float | None = None,
    ) -> None:
        """Build the discrete sigma and timestep schedule for ``num_inference_steps``."""
        if self.config.use_dynamic_shifting and mu is None:
            raise ValueError("FlowMatchEulerDiscreteScheduler requires mu when use_dynamic_shifting=True.")
        if sigmas is None:
            if num_inference_steps is None:
                raise ValueError("Provide either num_inference_steps or explicit sigmas.")
            raw = np.linspace(
                self.sigma_max * self.config.num_train_timesteps,
                self.sigma_min * self.config.num_train_timesteps,
                num_inference_steps,
                dtype=np.float32,
            )
            sigma_tensor = torch.from_numpy(raw) / self.config.num_train_timesteps
        else:
            sigma_tensor = torch.as_tensor(np.asarray(sigmas, dtype=np.float32), dtype=torch.float32)
            num_inference_steps = int(sigma_tensor.numel())

        self.num_inference_steps = num_inference_steps
        if self.config.use_dynamic_shifting:
            assert mu is not None
            sigma_tensor = apply_flow_time_shift(sigma_tensor, mu=mu, shift_type=self.config.time_shift_type)
        else:
            shift = self.config.shift
            sigma_tensor = shift * sigma_tensor / (1.0 + (shift - 1.0) * sigma_tensor)

        if self.config.shift_terminal:
            sigma_tensor = self._stretch_to_terminal(sigma_tensor)

        sigma_tensor = sigma_tensor.to(dtype=torch.float32, device=device)
        timesteps = sigma_tensor * self.config.num_train_timesteps
        if self.config.invert_sigmas:
            sigma_tensor = 1.0 - sigma_tensor
            timesteps = sigma_tensor * self.config.num_train_timesteps
            terminal = torch.ones(1, dtype=torch.float32, device=sigma_tensor.device)
        else:
            terminal = torch.zeros(1, dtype=torch.float32, device=sigma_tensor.device)

        self.timesteps = timesteps
        self.sigmas = torch.cat([sigma_tensor, terminal], dim=0)
        self._step_index = None
        self._begin_index = None

    def index_for_timestep(self, timestep: torch.Tensor | float) -> int:
        """Locate ``timestep`` inside ``self.timesteps``."""
        target = timestep.to(self.timesteps.device) if isinstance(timestep, torch.Tensor) else timestep
        indices = (self.timesteps == target).nonzero()
        pos = 1 if len(indices) > 1 else 0
        return int(indices[pos].item())

    def step(
        self,
        model_output: torch.Tensor,
        timestep: float | torch.Tensor,
        sample: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> FlowMatchSchedulerOutput | tuple[torch.Tensor]:
        """Advance ``sample`` by one Euler flow step from ``sigma_i`` to ``sigma_{i+1}``."""
        if isinstance(timestep, int) or (
            isinstance(timestep, torch.Tensor) and timestep.dtype in (torch.int32, torch.int64)
        ):
            raise ValueError("Pass a float timestep from scheduler.timesteps to FlowMatchEulerDiscreteScheduler.step.")
        if self._step_index is None:
            self._step_index = (
                self._begin_index if self._begin_index is not None else self.index_for_timestep(timestep)
            )

        sample_fp32 = sample.to(torch.float32)
        sigma = self.sigmas[self._step_index]
        sigma_next = self.sigmas[self._step_index + 1]
        if self.config.stochastic_sampling:
            x0 = sample_fp32 - sigma * model_output.to(torch.float32)
            noise = torch.randn(sample_fp32.shape, generator=generator, device=sample_fp32.device, dtype=torch.float32)
            prev_sample = (1.0 - sigma_next) * x0 + sigma_next * noise
        else:
            dt = sigma_next - sigma
            prev_sample = sample_fp32 + dt * model_output.to(torch.float32)

        self._step_index += 1
        prev_sample = prev_sample.to(model_output.dtype)
        if not return_dict:
            return (prev_sample,)
        return FlowMatchSchedulerOutput(prev_sample=prev_sample)


def load_qwen_image_scheduler(repo_dir: str | Path) -> FlowMatchEulerDiscreteScheduler:
    """Load ``FlowMatchEulerDiscreteScheduler`` from ``<repo_dir>/scheduler/scheduler_config.json``."""
    cfg_path = Path(repo_dir) / "scheduler" / "scheduler_config.json"
    config = FlowMatchSchedulerConfig.from_json_path(cfg_path) if cfg_path.is_file() else FlowMatchSchedulerConfig()
    return FlowMatchEulerDiscreteScheduler(config)
