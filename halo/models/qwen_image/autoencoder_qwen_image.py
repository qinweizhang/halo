"""Pure-PyTorch 64-channel RGBA spatial VAE (``AutoencoderKLQwenImage21``) for Qwen-Image-2.1."""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import PreTrainedModel

from halo.models.qwen_image.configuration_qwen_image import QwenImage21VAEConfig

CACHE_T = 2


class DiagonalGaussianDistribution:
    """Diagonal Gaussian latent posterior parameterized by ``[mean, logvar]`` along channel axis 1."""

    def __init__(self, parameters: torch.Tensor) -> None:
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)

    def mode(self) -> torch.Tensor:
        """Return posterior mean ``self.mean``."""
        return self.mean

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw a reparameterized sample from the posterior."""
        noise = torch.randn(self.mean.shape, generator=generator, device=self.mean.device, dtype=self.mean.dtype)
        return self.mean + self.std * noise


@dataclass
class AutoencoderKLOutput:
    """Output of ``AutoencoderKLQwenImage21.encode``."""

    latent_dist: DiagonalGaussianDistribution


@dataclass
class DecoderOutput:
    """Output of ``AutoencoderKLQwenImage21.decode``."""

    sample: torch.Tensor


class QwenImage21AvgDown3D(nn.Module):
    """3D group-averaging residual downsample shortcut."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        factor = factor_t * factor_s * factor_s
        if in_channels * factor % out_channels != 0:
            raise ValueError(
                f"in_channels ({in_channels}) * factor ({factor}) must be divisible by out_channels ({out_channels})."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor
        self.group_size = in_channels * factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        batch, channels, frames, height, width = x.shape
        x = x.view(
            batch,
            channels,
            frames // self.factor_t,
            self.factor_t,
            height // self.factor_s,
            self.factor_s,
            width // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(
            batch,
            self.out_channels,
            self.group_size,
            frames // self.factor_t,
            height // self.factor_s,
            width // self.factor_s,
        )
        return x.mean(dim=2)


class QwenImage21DupUp3D(nn.Module):
    """3D channel-repeating residual upsample shortcut."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        if out_channels * self.factor % in_channels != 0:
            raise ValueError(
                f"out_channels ({out_channels}) * factor ({self.factor}) must be divisible by in_channels ({in_channels})."
            )
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class QwenImage21CausalConv3d(nn.Conv2d):
    """Single-frame specialization of Wan's causal 3D convolution stored as 2D weights."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self._spatial_padding = (self.padding[1], self.padding[1], self.padding[0], self.padding[0])
        self.padding = (0, 0)

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        if cache_x is not None:
            raise ValueError(
                "QwenImage21CausalConv3d folds single-frame inputs and accepts no temporal feature cache."
            )
        squeezed = F.pad(x.squeeze(2), self._spatial_padding)
        return super().forward(squeezed).unsqueeze(2)


class QwenImage21ChannelRMSNorm(nn.Module):
    """Channel-first RMS normalization matching ``gamma`` checkpoint weights."""

    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False) -> None:
        super().__init__()
        broadcast_dims = (1, 1) if images else (1, 1, 1)
        shape = (dim, *broadcast_dims) if channel_first else (dim,)
        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias: nn.Parameter | float = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fp32_norm = x.dtype in (torch.float16, torch.bfloat16)
        normalized = F.normalize(x.float() if fp32_norm else x, dim=(1 if self.channel_first else -1)).to(x.dtype)
        return normalized * self.scale * self.gamma.to(x.dtype) + (
            self.bias.to(x.dtype) if isinstance(self.bias, torch.Tensor) else self.bias
        )


class QwenImage21Upsample(nn.Upsample):
    """Nearest-exact upsampling computed in fp32 and cast back to input dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type_as(x)


class QwenImage21Resample(nn.Module):
    """Spatial and temporal up/downsampling layer."""

    def __init__(self, dim: int, mode: str, upsample_out_dim: int | None = None) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode
        out_dim = dim // 2 if upsample_out_dim is None else upsample_out_dim

        if mode == "upsample2d":
            self.resample: nn.Module = nn.Sequential(
                QwenImage21Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, out_dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                QwenImage21Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, out_dim, 3, padding=1),
            )
            self.time_conv = QwenImage21CausalConv3d(dim, dim * 2, (1, 1), padding=(0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == "downsample3d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = QwenImage21CausalConv3d(dim, dim, (1, 1), stride=(1, 1), padding=(0, 0))
        else:
            self.resample = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        batch, channels, frames, height, width = x.size()
        if self.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cached = feat_cache[idx]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and isinstance(cached, torch.Tensor):
                    cache_x = torch.cat([cached[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
                elif cache_x.shape[2] < 2 and cached == "Rep":
                    cache_x = torch.cat([torch.zeros_like(cache_x), cache_x], dim=2)
                x = self.time_conv(x) if cached == "Rep" else self.time_conv(x, cached)  # type: ignore[arg-type]
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                x = x.reshape(batch, 2, channels, frames, height, width)
                x = torch.stack((x[:, 0], x[:, 1]), 3).reshape(batch, channels, frames * 2, height, width)

        cur_t = x.shape[2]
        flat = x.permute(0, 2, 1, 3, 4).reshape(batch * cur_t, channels, height, width)
        resampled = self.resample(flat)
        x = resampled.view(batch, cur_t, resampled.size(1), resampled.size(2), resampled.size(3)).permute(
            0, 2, 1, 3, 4
        )

        if self.mode == "downsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x.clone()
                feat_idx[0] += 1
            else:
                prev = feat_cache[idx]
                assert isinstance(prev, torch.Tensor)
                cache_x = x[:, :, -1:, :, :].clone()
                x = self.time_conv(torch.cat([prev[:, :, -1:, :, :], x], dim=2))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class QwenImage21ResidualBlock(nn.Module):
    """Residual block of ``AutoencoderKLQwenImage21``."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.nonlinearity = nn.SiLU()
        self.norm1 = QwenImage21ChannelRMSNorm(in_dim, images=False)
        self.conv1 = QwenImage21CausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = QwenImage21ChannelRMSNorm(out_dim, images=False)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = QwenImage21CausalConv3d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut: nn.Module = (
            QwenImage21CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        shortcut = self.conv_shortcut(x)
        x = self.nonlinearity(self.norm1(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cached = feat_cache[idx]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and isinstance(cached, torch.Tensor):
                cache_x = torch.cat([cached[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv1(x, cached if isinstance(cached, torch.Tensor) else None)
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        x = self.dropout(self.nonlinearity(self.norm2(x)))
        if feat_cache is not None:
            idx = feat_idx[0]
            cached = feat_cache[idx]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and isinstance(cached, torch.Tensor):
                cache_x = torch.cat([cached[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv2(x, cached if isinstance(cached, torch.Tensor) else None)
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv2(x)
        return x + shortcut


class QwenImage21AttentionBlock(nn.Module):
    """Single-head spatial attention block inside the VAE middle layer."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.norm = QwenImage21ChannelRMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        batch, channels, frames, height, width = x.size()
        flat = self.norm(x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width))
        qkv = self.to_qkv(flat).reshape(batch * frames, 1, channels * 3, -1).permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = self.proj(attn.squeeze(1).permute(0, 2, 1).reshape(batch * frames, channels, height, width))
        return out.view(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4) + identity


class QwenImage21MidBlock(nn.Module):
    """VAE middle block alternating residual and spatial-attention layers."""

    def __init__(self, dim: int, dropout: float = 0.0, num_layers: int = 1) -> None:
        super().__init__()
        resnets = [QwenImage21ResidualBlock(dim, dim, dropout)]
        attentions = []
        for _ in range(num_layers):
            attentions.append(QwenImage21AttentionBlock(dim))
            resnets.append(QwenImage21ResidualBlock(dim, dim, dropout))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        x = self.resnets[0](x, feat_cache=feat_cache, feat_idx=feat_idx)
        for attn, resnet in zip(self.attentions, self.resnets[1:], strict=True):
            x = resnet(attn(x), feat_cache=feat_cache, feat_idx=feat_idx)
        return x


class QwenImage21ResidualDownBlock(nn.Module):
    """Residual downsampling block with ``QwenImage21AvgDown3D`` shortcut."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        num_res_blocks: int,
        *,
        temperal_downsample: bool = False,
        down_flag: bool = False,
    ) -> None:
        super().__init__()
        self.avg_shortcut = QwenImage21AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        resnets = []
        cur = in_dim
        for _ in range(num_res_blocks):
            resnets.append(QwenImage21ResidualBlock(cur, out_dim, dropout))
            cur = out_dim
        self.resnets = nn.ModuleList(resnets)
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler: QwenImage21Resample | None = QwenImage21Resample(out_dim, mode=mode)
        else:
            self.downsampler = None

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        x_copy = x.clone()
        for resnet in self.resnets:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.downsampler is not None:
            x = self.downsampler(x, feat_cache=feat_cache, feat_idx=feat_idx)
        return x + self.avg_shortcut(x_copy)


class QwenImage21Encoder3d(nn.Module):
    """Encoder trunk of ``AutoencoderKLQwenImage21``."""

    def __init__(
        self,
        in_channels: int = 4,
        dim: int = 96,
        z_dim: int = 128,
        dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8),
        num_res_blocks: int = 2,
        attn_scales: tuple[float, ...] = (),
        temperal_downsample: tuple[bool, ...] = (False, True, True, True),
        dropout: float = 0.0,
        is_residual: bool = True,
    ) -> None:
        super().__init__()
        self.nonlinearity = nn.SiLU()
        dims = [dim * u for u in (1, *dim_mult)]
        scale = 1.0

        self.conv_in = QwenImage21CausalConv3d(in_channels, dims[0], 3, padding=1)
        self.down_blocks = nn.ModuleList()
        out_dim = dims[-1]
        for idx, (in_dim, next_dim) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            out_dim = next_dim
            is_last = idx == len(dim_mult) - 1
            if is_residual:
                self.down_blocks.append(
                    QwenImage21ResidualDownBlock(
                        in_dim,
                        out_dim,
                        dropout,
                        num_res_blocks,
                        temperal_downsample=temperal_downsample[idx] if not is_last else False,
                        down_flag=not is_last,
                    )
                )
            else:
                cur = in_dim
                for _ in range(num_res_blocks):
                    self.down_blocks.append(QwenImage21ResidualBlock(cur, out_dim, dropout))
                    if scale in attn_scales:
                        self.down_blocks.append(QwenImage21AttentionBlock(out_dim))
                    cur = out_dim
                if not is_last:
                    mode = "downsample3d" if temperal_downsample[idx] else "downsample2d"
                    self.down_blocks.append(QwenImage21Resample(out_dim, mode=mode))
                    scale /= 2.0

        self.mid_block = QwenImage21MidBlock(out_dim, dropout, num_layers=1)
        self.norm_out = QwenImage21ChannelRMSNorm(out_dim, images=False)
        self.conv_out = QwenImage21CausalConv3d(out_dim, z_dim, 3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        if feat_cache is not None:
            idx = feat_idx[0]
            cached = feat_cache[idx]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and isinstance(cached, torch.Tensor):
                cache_x = torch.cat([cached[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_in(x, cached if isinstance(cached, torch.Tensor) else None)
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)

        for layer in self.down_blocks:
            x = layer(x, feat_cache=feat_cache, feat_idx=feat_idx) if feat_cache is not None else layer(x)

        x = self.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
        x = self.nonlinearity(self.norm_out(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cached = feat_cache[idx]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and isinstance(cached, torch.Tensor):
                cache_x = torch.cat([cached[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_out(x, cached if isinstance(cached, torch.Tensor) else None)
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x


class QwenImage21ResidualUpBlock(nn.Module):
    """Residual upsampling block with ``QwenImage21DupUp3D`` shortcut."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        *,
        temperal_upsample: bool = False,
        up_flag: bool = False,
    ) -> None:
        super().__init__()
        self.avg_shortcut = (
            QwenImage21DupUp3D(in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2)
            if up_flag
            else None
        )
        resnets = []
        cur = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(QwenImage21ResidualBlock(cur, out_dim, dropout))
            cur = out_dim
        self.resnets = nn.ModuleList(resnets)
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            self.upsampler: QwenImage21Resample | None = QwenImage21Resample(
                out_dim, mode=mode, upsample_out_dim=out_dim
            )
        else:
            self.upsampler = None

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        x_copy = x.clone()
        for resnet in self.resnets:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx) if feat_cache is not None else resnet(x)
        if self.upsampler is not None:
            x = (
                self.upsampler(x, feat_cache=feat_cache, feat_idx=feat_idx)
                if feat_cache is not None
                else self.upsampler(x)
            )
        if self.avg_shortcut is not None:
            x = x + self.avg_shortcut(x_copy, first_chunk=first_chunk)
        return x


class QwenImage21UpBlock(nn.Module):
    """Non-residual upsampling block."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        upsample_mode: str | None = None,
    ) -> None:
        super().__init__()
        resnets = []
        cur = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(QwenImage21ResidualBlock(cur, out_dim, dropout))
            cur = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = (
            nn.ModuleList([QwenImage21Resample(out_dim, mode=upsample_mode)]) if upsample_mode is not None else None
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        del first_chunk
        if feat_idx is None:
            feat_idx = [0]
        for resnet in self.resnets:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx) if feat_cache is not None else resnet(x)
        if self.upsamplers is not None:
            x = (
                self.upsamplers[0](x, feat_cache=feat_cache, feat_idx=feat_idx)
                if feat_cache is not None
                else self.upsamplers[0](x)
            )
        return x


class QwenImage21Decoder3d(nn.Module):
    """Decoder trunk of ``AutoencoderKLQwenImage21``."""

    def __init__(
        self,
        dim: int = 144,
        z_dim: int = 64,
        dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8),
        num_res_blocks: int = 2,
        temperal_upsample: tuple[bool, ...] = (True, True, True, False),
        dropout: float = 0.0,
        out_channels: int = 4,
        is_residual: bool = True,
    ) -> None:
        super().__init__()
        self.nonlinearity = nn.SiLU()
        dims = [dim * u for u in (dim_mult[-1], *dim_mult[::-1])]
        self.conv_in = QwenImage21CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.mid_block = QwenImage21MidBlock(dims[0], dropout, num_layers=1)

        self.up_blocks = nn.ModuleList()
        out_dim = dims[-1]
        for idx, (raw_in_dim, next_dim) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            in_dim = raw_in_dim // 2 if (idx > 0 and not is_residual) else raw_in_dim
            out_dim = next_dim
            up_flag = idx != len(dim_mult) - 1
            upsample_mode: str | None = None
            if up_flag and temperal_upsample[idx]:
                upsample_mode = "upsample3d"
            elif up_flag:
                upsample_mode = "upsample2d"
            if is_residual:
                self.up_blocks.append(
                    QwenImage21ResidualUpBlock(
                        in_dim=in_dim,
                        out_dim=out_dim,
                        num_res_blocks=num_res_blocks,
                        dropout=dropout,
                        temperal_upsample=temperal_upsample[idx] if up_flag else False,
                        up_flag=up_flag,
                    )
                )
            else:
                self.up_blocks.append(
                    QwenImage21UpBlock(
                        in_dim=in_dim,
                        out_dim=out_dim,
                        num_res_blocks=num_res_blocks,
                        dropout=dropout,
                        upsample_mode=upsample_mode,
                    )
                )

        self.norm_out = QwenImage21ChannelRMSNorm(out_dim, images=False)
        self.conv_out = QwenImage21CausalConv3d(out_dim, out_channels, 3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        if feat_cache is not None:
            idx = feat_idx[0]
            cached = feat_cache[idx]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and isinstance(cached, torch.Tensor):
                cache_x = torch.cat([cached[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_in(x, cached if isinstance(cached, torch.Tensor) else None)
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)

        x = self.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
        for up_block in self.up_blocks:
            x = up_block(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)

        x = self.nonlinearity(self.norm_out(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cached = feat_cache[idx]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and isinstance(cached, torch.Tensor):
                cache_x = torch.cat([cached[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_out(x, cached if isinstance(cached, torch.Tensor) else None)
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x


class AutoencoderKLQwenImage21(PreTrainedModel):
    """64-channel RGBA spatial VAE for Qwen-Image-2.1 wrapped as a ``transformers.PreTrainedModel``."""

    config_class = QwenImage21VAEConfig

    def __init__(self, config: QwenImage21VAEConfig) -> None:
        super().__init__(config)
        self.z_dim = config.z_dim
        temperal_downsample = tuple(config.temperal_downsample)
        temperal_upsample = temperal_downsample[::-1]
        dim_mult = tuple(config.dim_mult)
        attn_scales = tuple(config.attn_scales)

        self.encoder = QwenImage21Encoder3d(
            in_channels=config.in_channels,
            dim=config.base_dim,
            z_dim=config.z_dim * 2,
            dim_mult=dim_mult,
            num_res_blocks=config.num_res_blocks,
            attn_scales=attn_scales,
            temperal_downsample=temperal_downsample,
            dropout=config.dropout,
            is_residual=config.is_residual,
        )
        self.quant_conv = QwenImage21CausalConv3d(config.z_dim * 2, config.z_dim * 2, 1)
        self.post_quant_conv = QwenImage21CausalConv3d(config.z_dim, config.z_dim, 1)
        self.decoder = QwenImage21Decoder3d(
            dim=config.decoder_base_dim,
            z_dim=config.z_dim,
            dim_mult=dim_mult,
            num_res_blocks=config.num_res_blocks,
            temperal_upsample=temperal_upsample,
            dropout=config.dropout,
            out_channels=config.out_channels,
            is_residual=config.is_residual,
        )
        self.spatial_compression_ratio = config.scale_factor_spatial or 16
        self._cached_conv_counts = {
            "decoder": sum(isinstance(m, QwenImage21CausalConv3d) for m in self.decoder.modules()),
            "encoder": sum(isinstance(m, QwenImage21CausalConv3d) for m in self.encoder.modules()),
        }
        self._feat_map: list[torch.Tensor | str | None] = []
        self._enc_feat_map: list[torch.Tensor | str | None] = []
        self._conv_idx = [0]
        self._enc_conv_idx = [0]
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def clear_cache(self) -> None:
        """Reset temporal feature caches before an encode or decode pass."""
        self._conv_idx = [0]
        self._feat_map = [None] * self._cached_conv_counts["decoder"]
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._cached_conv_counts["encoder"]

    def _encode_frames(self, x: torch.Tensor) -> torch.Tensor:
        num_frame = x.shape[2]
        self.clear_cache()
        chunks = 1 + (num_frame - 1) // 4
        out: torch.Tensor | None = None
        for idx in range(chunks):
            self._enc_conv_idx = [0]
            if idx == 0:
                out = self.encoder(x[:, :, :1, :, :], feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx)
            else:
                part = self.encoder(
                    x[:, :, 1 + 4 * (idx - 1) : 1 + 4 * idx, :, :],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
                assert out is not None
                out = torch.cat([out, part], dim=2)
        assert out is not None
        encoded = self.quant_conv(out)
        self.clear_cache()
        return encoded

    def encode(
        self, x: torch.Tensor, *, return_dict: bool = True
    ) -> AutoencoderKLOutput | tuple[DiagonalGaussianDistribution]:
        """Encode 5D ``[B, 4, 1, H, W]`` RGBA pixels in ``[-1, 1]`` to a ``DiagonalGaussianDistribution``."""
        posterior = DiagonalGaussianDistribution(self._encode_frames(x))
        if not return_dict:
            return (posterior,)
        return AutoencoderKLOutput(latent_dist=posterior)

    def decode(self, z: torch.Tensor, *, return_dict: bool = True) -> DecoderOutput | tuple[torch.Tensor]:
        """Decode unnormalized 5D ``[B, 64, 1, H_lat, W_lat]`` latents back to ``[-1, 1]`` RGBA tensors."""
        num_frame = z.shape[2]
        self.clear_cache()
        hidden = self.post_quant_conv(z)
        out: torch.Tensor | None = None
        for idx in range(num_frame):
            self._conv_idx = [0]
            frame_out = self.decoder(
                hidden[:, :, idx : idx + 1, :, :],
                feat_cache=self._feat_map,
                feat_idx=self._conv_idx,
                first_chunk=(idx == 0),
            )
            out = frame_out if out is None else torch.cat([out, frame_out], dim=2)
        assert out is not None
        clamped = torch.clamp(out, min=-1.0, max=1.0)
        self.clear_cache()
        if not return_dict:
            return (clamped,)
        return DecoderOutput(sample=clamped)

    def encode_normalized(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 4, 1, H, W]`` RGBA images to posterior mode normalized by ``latents_mean`` and ``latents_std``."""
        latents = self.encode(x).latent_dist.mode()
        mean = torch.tensor(self.config.latents_mean, device=latents.device, dtype=latents.dtype).view(
            1, self.z_dim, 1, 1, 1
        )
        std = torch.tensor(self.config.latents_std, device=latents.device, dtype=latents.dtype).view(
            1, self.z_dim, 1, 1, 1
        )
        return (latents - mean) / std

    def decode_normalized(self, latents: torch.Tensor) -> torch.Tensor:
        """Unnormalize ``[B, 64, 1, H_lat, W_lat]`` latents and decode to ``[B, 4, H, W]`` in ``[-1, 1]``."""
        mean = torch.tensor(self.config.latents_mean, device=latents.device, dtype=latents.dtype).view(
            1, self.z_dim, 1, 1, 1
        )
        std = torch.tensor(self.config.latents_std, device=latents.device, dtype=latents.dtype).view(
            1, self.z_dim, 1, 1, 1
        )
        decoded = self.decode(latents * std + mean).sample
        return decoded[:, :, 0]


def load_qwen_image_vae(
    repo_or_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> AutoencoderKLQwenImage21:
    """Load ``AutoencoderKLQwenImage21`` from ``<repo_or_dir>/vae`` or a standalone VAE folder."""
    root = Path(repo_or_dir)
    vae_dir = root / "vae" if (root / "vae" / "config.json").is_file() else root
    config = QwenImage21VAEConfig.from_json_path(vae_dir / "config.json")
    with torch.device("meta"):
        vae = AutoencoderKLQwenImage21(config)
    weight_file = (
        vae_dir / "diffusion_pytorch_model.safetensors"
        if (vae_dir / "diffusion_pytorch_model.safetensors").is_file()
        else vae_dir / "model.safetensors"
    )
    state_dict = load_file(str(weight_file), device="cpu")
    cast_state = {
        key: tensor.to(dtype=dtype) if tensor.is_floating_point() else tensor for key, tensor in state_dict.items()
    }
    missing, unexpected = vae.load_state_dict(cast_state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(
            f"AutoencoderKLQwenImage21 weight mismatch from {vae_dir}: missing={missing}, unexpected={unexpected}"
        )
    vae.eval()
    vae.requires_grad_(False)
    return vae
