# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Convolution modules."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

__all__ = (
    "SPDConv",
    "CoordAtt",
    # "Concat",
    # "Conv",
    # "Conv2",
    # "ConvTranspose",
    # "DWConv",
    # "DWConvTranspose2d",
    # "Focus",
    # "GhostConv",
    # "Index",
    # "LightConv",
    # "RepConv",
    # "SpatialAttention",
)


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Compute padding for 'same' shape outputs.

    Args:
        k (int | list[int]): Kernel size.
        p (int | list[int], optional): Padding. If None, it is computed automatically.
        d (int): Dilation.

    Returns:
        (int | list[int]): Padding size.
    """
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class SPDConv(nn.Module):
    def __init__(self, c1, c2, stride=2):
        super().__init__()
        self.stride = stride
        # 经过 space_to_depth 后通道数膨胀 stride*stride 倍
        self.conv = nn.Conv2d(c1 * (stride ** 2), c2, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        b, c, h, w = x.shape
        s = self.stride
        # Space-to-Depth 转换
        x = x.view(b, c, h // s, s, w // s, s)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(b, c * (s ** 2), h // s, w // s)
        return self.act(self.bn(self.conv(x)))


class h_sigmoid(nn.Module):
    """Hard-sigmoid used by Coordinate Attention."""

    def __init__(self, inplace: bool = True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    """Hard-swish used by Coordinate Attention."""

    def __init__(self, inplace: bool = True):
        super().__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    """Coordinate Attention.

    Encodes channel attention along height and width axes separately, then
    reweights features with the two attention maps.

    Paper: https://arxiv.org/abs/2103.02907
    Official: https://github.com/houqb/CoordAttention

    Args:
        c1 (int): Input/output channels (attention does not change channels).
        reduction (int): Channel reduction ratio for the shared 1x1 transform.
    """

    def __init__(self, c1: int, reduction: int = 32):
        super().__init__()
        mip = max(8, c1 // reduction)

        self.conv1 = nn.Conv2d(c1, mip, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()
        self.conv_h = nn.Conv2d(mip, c1, 1, 1, 0, bias=False)
        self.conv_w = nn.Conv2d(mip, c1, 1, 1, 0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply coordinate attention: out = x * a_h * a_w."""
        identity = x
        _, _, h, w = x.shape

        # X Avg Pool -> (B, C, H, 1); Y Avg Pool -> (B, C, 1, W)
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # (B, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)  # (B, C, H+W, 1)
        y = self.act(self.bn1(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # (B, C, 1, W)

        a_h = self.conv_h(x_h).sigmoid()  # (B, C, H, 1)
        a_w = self.conv_w(x_w).sigmoid()  # (B, C, 1, W)
        return identity * a_h * a_w