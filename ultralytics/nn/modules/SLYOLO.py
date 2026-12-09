# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""SL-YOLO modules (arXiv:2411.11477).

Paper: SL-YOLO: A Stronger and Lighter Drone Target Detection Model
DCB: 3x3 Conv → Depthwise Conv → 1x1 Pointwise → RepVGGDW
C2fDCB: C2f with Bottleneck replaced by DCB
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


__all__ = ("SL_C2fDCB",
           'SL_C3k2DCB',
              'SL_C3kDCB',
           )

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class SL_Conv(nn.Module):
    """Standard convolution: Conv2d + BatchNorm + activation (paper Conv)."""

    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Apply fused convolution and activation."""
        return self.act(self.conv(x))


class SL_DWConv(SL_Conv):
    """Depth-wise convolution (g = gcd(c1, c2); equals c1 when c1 == c2)."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        """Initialize depth-wise convolution."""
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class SL_RepVGGDW(torch.nn.Module):
    """RepVGG-style depth-wise block: 7x7 DW + 3x3 DW (train); fuse for deploy."""

    def __init__(self, ed) -> None:
        """Initialize RepVGGDW with depthwise 7x7 and 3x3 branches."""
        super().__init__()
        self.conv = SL_Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = SL_Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x):
        """Forward with parallel 7x7 and 3x3 depthwise convolutions."""
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x):
        """Forward after branch fusion."""
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        """Fuse 7x7 and 3x3 depthwise convolutions into a single conv."""
        from ..tasks import fuse_conv_and_bn

        conv = fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = torch.nn.functional.pad(conv1.weight, [2, 2, 2, 2])
        conv1_b = conv1.bias

        conv.weight.data.copy_(conv_w + conv1_w)
        conv.bias.data.copy_(conv_b + conv1_b)

        self.conv = conv
        del self.conv1


class SL_DCB(nn.Module):
    """Depthwise Convolution Block (DCB) from SL-YOLO (arXiv:2411.11477 §3.3.1).

    Paper order: 3×3 standard Conv → channel-wise (DW) Conv → 1×1 pointwise → RepVGGDW.
    Optional C2f-style shortcut when c1 == c2 (YAML shortcut flag), matching C2f Bottleneck usage.
    """

    def __init__(self, c1, c2, shortcut=False):
        """Initialize DCB.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Add residual when c1 == c2 (C2f Bottleneck convention).
        """
        super().__init__()
        self.cv1 = SL_Conv(c1, c2, 3, 1)  # 3×3 standard conv
        self.dwconv = SL_DWConv(c2, c2, 3, 1)  # depthwise 3×3
        self.cv2 = SL_Conv(c2, c2, 1, 1)  # 1×1 pointwise
        self.repvggdw = SL_RepVGGDW(c2)  # RepVGGDW
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Apply DCB: Conv3x3 → DW → PW → RepVGGDW (+ optional residual)."""
        y = self.repvggdw(self.cv2(self.dwconv(self.cv1(x))))
        return x + y if self.add else y


class SL_C2fDCB(nn.Module):
    """C2fDCB: C2f with Bottleneck replaced by DCB (SL-YOLO §3.3.1)."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize C2fDCB.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of DCB blocks.
            shortcut (bool): Enable DCB residual (as in backbone C2f).
            g (int): Unused; kept for C2f-compatible signature.
            e (float): Expansion ratio for hidden channels.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = SL_Conv(c1, 2 * self.c, 1, 1)
        self.m = nn.ModuleList(SL_DCB(self.c, self.c, shortcut) for _ in range(n))
        self.cv2 = SL_Conv((2 + n) * self.c, c2, 1)

    def forward(self, x):
        """Forward pass through C2fDCB."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

#-------------- 基于 C3k/C3k2 的 DCB 模块 ----------------
from .block import C3, C2f
class SL_C3kDCB(C3):  # 或自己写 cv1/cv2/cv3，与 C3k 同构
    """C3k with Bottleneck → DCB."""
    def __init__(self, c1, c2, n=1, shortcut=True, e=0.5):
        super().__init__(c1, c2, n, shortcut, g=1, e=e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(SL_DCB(c_, c_, shortcut) for _ in range(n)))


class SL_C3k2DCB(C2f):  # 与 C3k2 一样继承 C2f
    """C3k2 with Bottleneck/C3k → DCB."""
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            SL_C3kDCB(self.c, self.c, 2, shortcut) if c3k
            else SL_DCB(self.c, self.c, shortcut)
            for _ in range(n)
        )