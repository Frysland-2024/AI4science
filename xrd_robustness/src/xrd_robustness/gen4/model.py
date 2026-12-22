"""Gen4 multi-task 1D diffraction backbones and heads (P1).

Supports:
  - ``convnext_mt`` (default): multi-scale 1D ConvNeXt with AvgPool downsampling
    (avoiding MaxPool amplification of high-angle Cu Ka1/Ka2 doublets), DropPath,
    LayerScale, and position-preserving flattened representation across 7,000 bins.
  - ``resnet18_mt``: regularized ML4pXRDs-style ResNet-18-GN upgraded with AvgPool
    stem, DropPath, Head Dropout, and multi-task heads for controlled comparisons.
  - ``resnet18_mp9_mt``: regularized ResNet-18-GN restoring MaxPool stem (k=7) and
    uniform k=9 residual kernels (matching Gen3 peak-top resilience) with multi-task heads.

Both backbones expose a unified three-head output contract:
  - ``cs_logits``: [B, 7]   crystal system logits
  - ``sg_logits``: [B, 230] space group logits
  - ``lp_norm``:   [B, 6]   normalized conventional lattice params
                            [log1p(a), log1p(b), log1p(c), alpha/180, beta/180, gamma/180]
  - ``lp_physical``: [B, 6] physical conventional lattice params (a, b, c in A; angles in deg)
  - ``features``:  [B, D]   shared flattened feature vector
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TypedDict

import torch
from torch import nn
from torch.nn import functional as F

from .physics import GRID_BINS


class Gen4Output(TypedDict):
    cs_logits: torch.Tensor
    sg_logits: torch.Tensor
    lp_norm: torch.Tensor
    lp_physical: torch.Tensor
    features: torch.Tensor


@dataclass(frozen=True)
class Gen4ModelConfig:
    backbone: str = "convnext_mt"
    input_length: int = GRID_BINS
    num_cs_classes: int = 7
    num_sg_classes: int = 230
    # ConvNeXt1D multi-scale defaults tuned for exact Gen3 3,500-bin (0.02 deg) spectra:
    # Stem: Conv1d(1 -> 64, k=11, s=2) -> 1750; Stages: 1750 -> /5 (350) -> /5 (70) -> /5 (14) -> /1 (14).
    # Exact zero-remainder integer divisions; 256 * 14 = 3,584-d flattened feature vector.
    stem_kernel_size: int = 11
    stem_stride: int = 2
    channels: tuple[int, ...] = (64, 128, 192, 256)
    kernel_sizes: tuple[int, ...] = (25, 15, 9, 5)
    strides: tuple[int, ...] = (5, 5, 5, 1)
    blocks_per_stage: tuple[int, ...] = (2, 2, 2, 2)
    drop_path_rate: float = 0.30
    layer_scale_init: float = 1e-4
    head_dropout: float = 0.45
    # Regularized ResNet-18-GN defaults: multi-scale tapering large kernels + 512->256 bottleneck
    # aligning feat_dim to 3,584-d (matching convnext_mt head size, total ~18.7M params).
    resnet_kernel_sizes: tuple[int, int, int, int] = (25, 15, 9, 5)
    resnet_bottleneck_channels: int = 256
    cs_hidden: tuple[int, ...] = (1024, 512)
    sg_hidden: tuple[int, ...] = (1024, 512)
    lp_hidden: tuple[int, ...] = (512, 256)

    def validate(self) -> None:
        if self.backbone not in ("convnext_mt", "resnet18_mt", "resnet18_mp9_mt"):
            raise ValueError(f"unsupported Gen4 backbone: {self.backbone!r}")
        if self.input_length < 128:
            raise ValueError("input_length must be >= 128")
        if self.backbone == "convnext_mt":
            n = len(self.channels)
            if not (len(self.kernel_sizes) == len(self.strides) == len(self.blocks_per_stage) == n):
                raise ValueError("convnext_mt stage tuples must share equal length")
        else:
            if len(self.resnet_kernel_sizes) != 4 or any(k < 3 or k % 2 == 0 for k in self.resnet_kernel_sizes):
                raise ValueError("resnet_kernel_sizes must be 4 odd integers >= 3")
            if self.resnet_bottleneck_channels < 0:
                raise ValueError("resnet_bottleneck_channels must be >= 0")
        if not 0.0 <= self.drop_path_rate < 1.0 or not 0.0 <= self.head_dropout < 1.0:
            raise ValueError("drop_path_rate and head_dropout must lie in [0, 1)")


def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob <= 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep_prob)
    return x.div(keep_prob) * mask


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


class ConvNeXtBlock1D(nn.Module):
    """Pre-norm 1D ConvNeXt block with depthwise large kernel, LayerNorm, GELU, LayerScale, DropPath."""

    def __init__(
        self,
        dim: int,
        kernel_size: int,
        *,
        drop_path_rate: float = 0.0,
        layer_scale_init: float = 1e-4,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        if kernel_size % 2 == 0:
            raise ValueError("ConvNeXtBlock1D requires odd kernel_size for symmetric padding")
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init * torch.ones(dim)) if layer_scale_init > 0.0 else None
        )
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)  # [B, L, C]
        x = self.norm(x)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        if self.gamma is not None:
            x = x * self.gamma
        x = x.transpose(1, 2)  # [B, C, L]
        return shortcut + self.drop_path(x)


class ConvNeXtStage1D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int,
        num_blocks: int,
        drop_rates: list[float],
        layer_scale_init: float,
    ) -> None:
        super().__init__()
        self.proj: nn.Module = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1),
                nn.GELU(),
            )
        )
        self.blocks = nn.Sequential(
            *[
                ConvNeXtBlock1D(
                    out_ch,
                    kernel_size,
                    drop_path_rate=drop_rates[i],
                    layer_scale_init=layer_scale_init,
                )
                for i in range(num_blocks)
            ]
        )
        self.pool = nn.AvgPool1d(kernel_size=stride, stride=stride, ceil_mode=True) if stride > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.blocks(x)
        return self.pool(x)


class _RegResBlock1D(nn.Module):
    """Regularized 1D residual block with GroupNorm and DropPath."""

    def __init__(self, in_ch: int, out_ch: int, stride: int, kernel_size: int, drop_prob: float) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.gn1 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.gn2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.act = nn.GELU()
        self.drop = DropPath(drop_prob) if drop_prob > 0.0 else nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(min(32, out_ch), out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.gn1(self.conv1(x)))
        y = self.gn2(self.conv2(y))
        return self.act(self.shortcut(x) + self.drop(y))


def _make_mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int, dropout: float) -> nn.Module:
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden:
        layers.append(nn.Linear(cur, h))
        layers.append(nn.LayerNorm(h))
        layers.append(nn.GELU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class Gen4MultiTaskModel(nn.Module):
    """Gen4 multi-task 1D diffraction network predicting crystal system, space group, and lattice."""

    def __init__(self, config: Gen4ModelConfig = Gen4ModelConfig()) -> None:
        super().__init__()
        config.validate()
        self.config = config

        if config.backbone == "convnext_mt":
            total_blocks = sum(config.blocks_per_stage)
            dpr = torch.linspace(0.0, config.drop_path_rate, steps=total_blocks).tolist()
            stem_ch = config.channels[0]
            stem_groups = next(g for g in (8, 4, 2, 1) if stem_ch % g == 0)
            self.stem = nn.Sequential(
                nn.Conv1d(
                    1,
                    stem_ch,
                    kernel_size=config.stem_kernel_size,
                    stride=config.stem_stride,
                    padding=config.stem_kernel_size // 2,
                    bias=False,
                ),
                nn.GroupNorm(stem_groups, stem_ch),
                nn.GELU(),
            )
            stages: list[nn.Module] = []
            in_ch = stem_ch
            cursor = 0
            for out_ch, k, s, nb in zip(
                config.channels, config.kernel_sizes, config.strides, config.blocks_per_stage
            ):
                stages.append(
                    ConvNeXtStage1D(
                        in_ch,
                        out_ch,
                        k,
                        s,
                        nb,
                        dpr[cursor : cursor + nb],
                        config.layer_scale_init,
                    )
                )
                cursor += nb
                in_ch = out_ch
            self.stages = nn.ModuleList(stages)
            self.head_proj: nn.Module = nn.Identity()
        else:
            is_mp9 = config.backbone == "resnet18_mp9_mt"
            # Regularized ResNet-18-GN: resnet18_mt (AvgPool + tapering large kernels)
            # or resnet18_mp9_mt (MaxPool stem k=7 + uniform k=9 residual kernels).
            stem_k = 7 if is_mp9 else 11
            stem_pool: nn.Module = (
                nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
                if is_mp9
                else nn.AvgPool1d(kernel_size=3, stride=2, padding=1)
            )
            stage_kernels = (9, 9, 9, 9) if is_mp9 else config.resnet_kernel_sizes
            self.stem = nn.Sequential(
                nn.Conv1d(1, 64, kernel_size=stem_k, stride=2, padding=stem_k // 2, bias=False),
                nn.GroupNorm(32, 64),
                nn.GELU(),
                stem_pool,
            )
            specs = ((64, 1, 2), (128, 4, 2), (256, 4, 2), (512, 4, 2))
            dpr = torch.linspace(0.0, config.drop_path_rate, steps=8).tolist()
            stages = []
            in_ch = 64
            cursor = 0
            for (out_ch, s, nb), ksz in zip(specs, stage_kernels):
                blocks = [_RegResBlock1D(in_ch, out_ch, s, ksz, dpr[cursor])]
                cursor += 1
                for _ in range(1, nb):
                    blocks.append(_RegResBlock1D(out_ch, out_ch, 1, ksz, dpr[cursor]))
                    cursor += 1
                stages.append(nn.Sequential(*blocks))
                in_ch = out_ch
            self.stages = nn.ModuleList(stages)
            if config.resnet_bottleneck_channels > 0:
                bn = config.resnet_bottleneck_channels
                gn_groups = next(g for g in (32, 16, 8, 4, 2, 1) if bn % g == 0)
                self.head_proj = nn.Sequential(
                    nn.Conv1d(512, bn, kernel_size=1, bias=False),
                    nn.GroupNorm(gn_groups, bn),
                    nn.GELU(),
                )
            else:
                self.head_proj = nn.Identity()

        with torch.no_grad():
            dummy = torch.zeros(1, 1, config.input_length)
            feat = self._forward_backbone(dummy)
            self.final_channels = int(feat.shape[1])
            self.final_length = int(feat.shape[2])
            self.feat_dim = self.final_channels * self.final_length

        self.feat_norm = nn.LayerNorm(self.feat_dim)
        self.cs_head = _make_mlp(self.feat_dim, config.cs_hidden, config.num_cs_classes, config.head_dropout)
        self.sg_head = _make_mlp(self.feat_dim, config.sg_hidden, config.num_sg_classes, config.head_dropout)
        self.lp_head = _make_mlp(self.feat_dim, config.lp_hidden, 6, config.head_dropout)

    def _forward_backbone(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        if self.config.backbone in ("resnet18_mt", "resnet18_mp9_mt") and x.shape[-1] > 16:
            x = F.avg_pool1d(x, kernel_size=2, stride=2, ceil_mode=True)
        return self.head_proj(x)

    def shared_probe_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return trainable parameters of the last shared backbone block for Adaptive JS probing."""
        last_stage = self.stages[-1]
        if isinstance(last_stage, ConvNeXtStage1D):
            params = tuple(p for p in last_stage.blocks[-1].parameters() if p.requires_grad)
        else:
            params = tuple(p for p in last_stage[-1].parameters() if p.requires_grad)
        if not params:
            raise ValueError("last shared backbone block has no trainable parameters")
        return params

    def shared_probe_names(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        probe = self.shared_probe_parameters()
        return tuple((k, tuple(p.shape)) for k, p in self.named_parameters() if any(p is q for q in probe))

    def forward(self, x: torch.Tensor) -> Gen4Output:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[1] != 1 or x.shape[-1] != self.config.input_length:
            raise ValueError(f"expected input shape [B, 1, {self.config.input_length}], got {tuple(x.shape)}")
        feat_map = self._forward_backbone(x)
        flat = self.feat_norm(torch.flatten(feat_map, 1))
        cs_logits = self.cs_head(flat)
        sg_logits = self.sg_head(flat)
        raw_lp = self.lp_head(flat)

        # Normalized space: lengths in log1p(A) bounded cleanly to [0, log1p(500)]; angles in [0, 1] -> [0, 180] deg.
        max_log_len = math.log1p(500.0)
        log_lens = torch.sigmoid(raw_lp[:, :3]) * max_log_len
        ang_frac = torch.sigmoid(raw_lp[:, 3:])
        lp_norm = torch.cat([log_lens, ang_frac], dim=1)
        lp_physical = torch.cat([torch.expm1(log_lens), ang_frac * 180.0], dim=1)

        return {
            "cs_logits": cs_logits,
            "sg_logits": sg_logits,
            "lp_norm": lp_norm,
            "lp_physical": lp_physical,
            "features": flat,
        }

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# Semantic aliases for downstream callers while preserving frozen checkpoint names.
MultiTaskPXRDConfig = Gen4ModelConfig
MultiTaskPXRDModel = Gen4MultiTaskModel
