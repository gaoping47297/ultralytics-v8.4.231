# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Tiny-object bbox similarity metrics: NWD (paper arXiv:2110.13389) and SimD (paper arXiv:2407.02394, IROS 2024).

Both papers attack the same root cause: IoU (and CIoU, which is IoU-based) is extremely sensitive to a
1-pixel location deviation on tiny boxes (IoU can drop from 0.53 to 0.06 for a 6x6 px object), which
destroys the ranking of candidate anchors during label assignment and starves tiny ground truths of
positive training samples. NWD and SimD replace the overlap-based metric with a smooth, overlap-free
similarity in [0, 1].

Local reference implementations (cloned into papers/):
    - NWD : papers/NWD/mmdet/models/losses/iou_loss.py            -> wasserstein_loss(), constant=12.8
    - SimD: papers/SimD/mmdet/structures/bbox/bbox_overlaps.py    -> mode='sim', x=6.13, y=4.59

NOTE on SimD constants: the paper defines the dimensionless normalization parameters m/n as statistics
computed over all (GT, anchor) pairs in the train set (Eq. 4-5). The official released code hard-codes
pre-computed constants (x=6.13 for width, y=4.59 for height). Because SimD divides center/size differences
by (w1 + w2) and (h1 + h2), it is dimensionless and coordinate-scale-invariant — x and y must NEVER be
scaled by FPN stride regardless of whether boxes are in pixels or stride units.

NOTE on NWD constant: the paper sets C to the mean absolute object size of the dataset in pixels
(AI-TOD = 12.8 px), so C must match the coordinate unit of the boxes:
    - In TAL (`TinyObjectTaskAlignedAssigner`), `v8DetectionLoss` passes boxes already multiplied back to
      pixel coordinates (`pred_bboxes * stride_tensor`, `gt_bboxes`), so pixel-space C applies directly.
    - In `BboxLoss` (`TinyObjectBboxLoss`), `v8DetectionLoss` passes stride-normalized boxes
      (`pred_bboxes`, `target_bboxes / stride_tensor`), so C is divided per foreground anchor by its own
      FPN level stride (exact: W2_stride / (C / stride) == W2_pixel / C).
"""

from __future__ import annotations

import torch

# Official pre-computed constants from the two reference repos (see module docstring).
NWD_DEFAULT_CONSTANT = 12.8  # NWD 'C': mean absolute object size of AI-TOD (pixels)
SIMD_DEFAULT_X = 6.13  # SimD dimensionless width-normalization constant (official repo)
SIMD_DEFAULT_Y = 4.59  # SimD dimensionless height-normalization constant (official repo)


def resolve_tiny_constants(
    metric: str, constant: float | None = None, constant_y: float | None = None
) -> tuple[float, float | None]:
    """Resolve metric-specific default normalization constants for NWD or SimD.

    Args:
        metric (str): Tiny-object similarity metric, either `"nwd"` or `"simd"`.
        constant (float | None): Optional user override for NWD `C` (pixels) or SimD `x` (dimensionless).
        constant_y (float | None): Optional user override for SimD `y` (dimensionless); ignored for NWD.

    Returns:
        (tuple[float, float | None]): `(C, None)` for NWD, or `(x, y)` for SimD. When `metric == "simd"` and
            only `constant` is set, `y` scales proportionally using the official `4.59 / 6.13` ratio.
    """
    if metric == "simd":
        x = float(SIMD_DEFAULT_X if constant is None else constant)
        y = float(
            (SIMD_DEFAULT_Y if constant is None else x * (SIMD_DEFAULT_Y / SIMD_DEFAULT_X))
            if constant_y is None
            else constant_y
        )
        return x, y
    return float(NWD_DEFAULT_CONSTANT if constant is None else constant), None


def bbox_nwd(
    box1: torch.Tensor, box2: torch.Tensor, constant: float | torch.Tensor = NWD_DEFAULT_CONSTANT
) -> torch.Tensor:
    """Normalized Wasserstein Distance (NWD) between two sets of boxes, per paper arXiv:2110.13389 Eq. 4-8.

    Each box (cx, cy, w, h) is modeled as a 2D Gaussian N(mu, Sigma) with Sigma = diag((w/2)^2, (h/2)^2)
    = diag(w^2/4, h^2/4) (the inscribed ellipse is the 1-sigma density contour, paper Eq. 1 & 4). For two
    such Gaussians the 2nd-order Wasserstein distance has the closed form (paper Eq. 6-7, same simplification
    as the official implementation):

        W2^2 = ||mu1 - mu2||^2 + ((w1 - w2)^2 + (h1 - h2)^2) / 4

    which equals the official code's `center_distance + wh_distance` (including `+ eps` inside `sqrt` to
    prevent infinite/NaN gradients when two boxes coincide, matching `iou_loss.py:243` and
    `metric_calculator.py:150`). NWD is the exponential normalization NWD = exp(-sqrt(W2^2 + eps) / C) in
    (0, 1] (paper Eq. 8): smooth w.r.t. location deviation and defined for non-overlapping boxes where IoU=0.

    Args:
        box1 (torch.Tensor): Boxes (..., 4) in xyxy format.
        box2 (torch.Tensor): Boxes (..., 4) in xyxy format, broadcastable against `box1`.
        constant (float | torch.Tensor): Normalization constant C (paper: dataset mean absolute object size,
            in the same coordinate unit as the boxes; may be a scalar or per-pair tensor).

    Returns:
        (torch.Tensor): NWD similarity in (0, 1], shape broadcast(box1, box2) without the last dim.
    """
    # xyxy -> centers (mu) and sizes (w, h); eps inside sqrt guards d/dx sqrt(x) at x=0 (identical boxes)
    # against NaN gradients during backpropagation, matching official `wasserstein_loss` (`center_distance + eps`).
    eps = 1e-7
    c1 = (box1[..., :2] + box1[..., 2:]) / 2
    c2 = (box2[..., :2] + box2[..., 2:]) / 2
    w1 = box1[..., 2] - box1[..., 0] + eps
    h1 = box1[..., 3] - box1[..., 1] + eps
    w2 = box2[..., 2] - box2[..., 0] + eps
    h2 = box2[..., 3] - box2[..., 1] + eps

    center_dist2 = (c1 - c2).pow(2).sum(-1)  # ||mu1 - mu2||^2
    wh_dist2 = ((w1 - w2).pow(2) + (h1 - h2).pow(2)) / 4  # ||Sigma1^(1/2) - Sigma2^(1/2)||_F^2
    return torch.exp(-torch.sqrt(center_dist2 + wh_dist2 + eps) / constant)


def bbox_simd(
    box1: torch.Tensor,
    box2: torch.Tensor,
    x: float = SIMD_DEFAULT_X,
    y: float = SIMD_DEFAULT_Y,
) -> torch.Tensor:
    """Similarity Distance (SimD) between two sets of boxes, per paper arXiv:2407.02394 Eq. 1-3.

    SimD combines location and shape similarity, each normalized by the *sum* of the two boxes' sizes so
    the metric is dimensionless and adapts to the object scale (paper Eq. 2-3):

        sim_location = sqrt(((xg - xa) / ((wg + wa) / x))^2 + ((yg - ya) / ((hg + ha) / y))^2)
        sim_shape    = sqrt(((wg - wa) / ((wg + wa) / x))^2 + ((hg - ha) / ((hg + ha) / y))^2)
        SimD         = exp(-(sim_location + sim_shape))

    (x, y) are the dimensionless normalization parameters m/n of paper Eq. 4-5; following the official
    released code we default to their pre-computed constants (x=6.13, y=4.59). SimD is in (0, 1] (equals ~1
    for identical boxes) and stays informative for non-overlapping tiny boxes.

    Args:
        box1 (torch.Tensor): Boxes (..., 4) in xyxy format.
        box2 (torch.Tensor): Boxes (..., 4) in xyxy format, broadcastable against `box1`.
        x (float): Dimensionless width normalization parameter (paper m; official default 6.13).
        y (float): Dimensionless height normalization parameter (paper n; official default 4.59).

    Returns:
        (torch.Tensor): SimD similarity in (0, 1], shape broadcast(box1, box2) without the last dim.
    """
    eps = 1e-7
    c1 = (box1[..., :2] + box1[..., 2:]) / 2 + eps  # centers, official code adds eps
    c2 = (box2[..., :2] + box2[..., 2:]) / 2 + eps
    w1 = box1[..., 2] - box1[..., 0] + eps
    h1 = box1[..., 3] - box1[..., 1] + eps
    w2 = box2[..., 2] - box2[..., 0] + eps
    h2 = box2[..., 3] - box2[..., 1] + eps

    # Clamp denominator sums so degenerate/negative-width decoded boxes (e.g. DFL-free reg_max=1 early in
    # training) cannot cause division by zero; add eps inside both sqrt() calls so autograd never produces
    # NaN when centers match (sim_loc=0) or sizes match (sim_shape=0).
    w_sum = (w1 + w2).clamp(min=eps) / x
    h_sum = (h1 + h2).clamp(min=eps) / y
    sim_loc = torch.sqrt(((c1[..., 0] - c2[..., 0]) / w_sum).pow(2) + ((c1[..., 1] - c2[..., 1]) / h_sum).pow(2) + eps)
    sim_shape = torch.sqrt(((w1 - w2) / w_sum).pow(2) + ((h1 - h2) / h_sum).pow(2) + eps)
    return torch.exp(-(sim_loc + sim_shape))
