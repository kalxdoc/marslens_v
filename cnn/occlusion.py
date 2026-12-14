"""Standalone batched occlusion sensitivity for MarsLens (56x56 patch, stride 28)."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch

OCCLUSION_IMAGE_SIZE = 224
OCCLUSION_PATCH_SIZE = 56
OCCLUSION_STRIDE = 28
OCCLUSION_GRID_DIM = (OCCLUSION_IMAGE_SIZE - OCCLUSION_PATCH_SIZE) // OCCLUSION_STRIDE + 1  # 7
OCCLUSION_BATCH_SIZE = OCCLUSION_GRID_DIM * OCCLUSION_GRID_DIM  # 49


def build_occlusion_batch(
    image_tensor: torch.Tensor,
    patch_size: int = OCCLUSION_PATCH_SIZE,
    stride: int = OCCLUSION_STRIDE,
    fill_value: float = 0.0,
) -> torch.Tensor:
    """Create a [49, 3, 224, 224] batch with a 56x56 neutral-grey patch per crop.

    Args:
        image_tensor: Single normalized image tensor of shape [3, 224, 224] or [1, 3, 224, 224]
            in [-1, 1] space (where 0.0 corresponds to mid-grey pixel value 127.5).
        patch_size: Side length of the square occluding patch (default 56).
        stride: Step size between patch origins (default 28).
        fill_value: Value written into occluded pixels (default 0.0).

    Returns:
        Tensor of shape [grid_dim * grid_dim, 3, H, W] on the same device and dtype.
    """
    if image_tensor.ndim == 4:
        if image_tensor.size(0) != 1:
            raise ValueError(f"Expected batch size 1, got {image_tensor.shape}")
        base = image_tensor.squeeze(0)
    elif image_tensor.ndim == 3:
        base = image_tensor
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got shape {image_tensor.shape}")

    _, height, width = base.shape
    grid_h = (height - patch_size) // stride + 1
    grid_w = (width - patch_size) // stride + 1
    batch = base.unsqueeze(0).repeat(grid_h * grid_w, 1, 1, 1).clone()

    idx = 0
    for row in range(grid_h):
        y0 = row * stride
        for col in range(grid_w):
            x0 = col * stride
            batch[idx, :, y0 : y0 + patch_size, x0 : x0 + patch_size] = fill_value
            idx += 1

    return batch


@torch.no_grad()
def compute_occlusion_sensitivity(
    predict_probs_fn: Callable[[torch.Tensor], torch.Tensor],
    image_tensor: torch.Tensor,
    target_class_idx: int,
    baseline_prob: float | None = None,
    patch_size: int = OCCLUSION_PATCH_SIZE,
    stride: int = OCCLUSION_STRIDE,
    fill_value: float = 0.0,
) -> dict[str, object]:
    """Compute a 7x7 probability-drop map using a single batched [49, 3, 224, 224] forward pass.

    Args:
        predict_probs_fn: Callable mapping [N, 3, 224, 224] -> [N, K] class probabilities.
        image_tensor: Single normalized image tensor [3, 224, 224] or [1, 3, 224, 224].
        target_class_idx: Class index to measure probability drop for.
        baseline_prob: Optional precomputed unoccluded probability for target_class_idx.
        patch_size: Square patch size (default 56).
        stride: Stride between patches (default 28).
        fill_value: Neutral grey fill in normalized [-1, 1] space (default 0.0).

    Returns:
        Dictionary containing:
            - grid: 7x7 numpy float32 array of non-negative probability drops
            - min_drop: minimum drop in grid
            - max_drop: maximum drop in grid
            - baseline_prob: unoccluded probability for target_class_idx
            - compute_ms: elapsed milliseconds
    """
    t0 = time.perf_counter()
    single = image_tensor.unsqueeze(0) if image_tensor.ndim == 3 else image_tensor

    if baseline_prob is None:
        base_probs = predict_probs_fn(single)
        baseline_prob = float(base_probs[0, target_class_idx].item())

    batch = build_occlusion_batch(
        single,
        patch_size=patch_size,
        stride=stride,
        fill_value=fill_value,
    )
    occluded_probs = predict_probs_fn(batch)[:, target_class_idx].detach().cpu().numpy()

    grid_dim = (single.shape[-1] - patch_size) // stride + 1
    drops = np.maximum(0.0, baseline_prob - occluded_probs).astype(np.float32)
    grid = drops.reshape(grid_dim, grid_dim)

    return {
        "grid": grid,
        "min_drop": float(grid.min()),
        "max_drop": float(grid.max()),
        "baseline_prob": float(baseline_prob),
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
