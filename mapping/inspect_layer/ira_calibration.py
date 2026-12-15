#!/usr/bin/env python3
"""Official IRA ECE: MulticlassCalibrationError, 10-bin L1.

Probability source:
  - Diffusion y0: ira_convert_to_prob (T=0.1737)
  - TextureClassifier logits: softmax (do NOT apply convert_to_prob)
Then the same torchmetrics ECE on the (N, C) probability matrix.
"""
from __future__ import annotations

import math
import numpy as np
import torch

IRA_TEMPERATURE = 0.1737
IRA_PROBABILITY_CONVERSION = "ira_distance_softmax_fp64_v1"


def ira_convert_to_prob(y0: torch.Tensor, temperature: float = IRA_TEMPERATURE) -> torch.Tensor:
    """Evaluate softmax(-(y0 - 1)^2 / T) without squaring large float32 values.

    Subtracting a reference logit leaves softmax unchanged. The difference of
    squared distances factors as (reference - y) * (reference + y - 2).
    Computing that difference in float64 also preserves the distinction
    between very large positive and negative samples of equal magnitude.
    Non-finite diffusion samples are rejected before any hard decision.
    """
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("IRA temperature must be finite and positive")
    if not y0.is_floating_point():
        raise TypeError("diffusion y0 must be a floating-point tensor")
    if y0.ndim < 1 or y0.shape[-1] == 0:
        raise ValueError("diffusion y0 must have a nonempty class dimension")
    if not torch.isfinite(y0).all().item():
        count = int((~torch.isfinite(y0)).sum().item())
        raise ValueError(f"diffusion y0 contains {count} NaN/Inf values")

    values = y0.to(dtype=torch.float64)
    distance = (values - 1.0).abs()
    nearest = distance == distance.amin(dim=-1, keepdim=True)
    # Prefer the positive candidate if subtracting 1 rounded an extreme +/- tie.
    reference = torch.where(nearest, values, torch.full_like(values, -torch.inf)).amax(dim=-1, keepdim=True)
    difference = reference - values
    relative_logits = difference * (reference + values - 2.0)
    relative_logits = torch.where(difference == 0, torch.zeros_like(relative_logits), relative_logits)
    probs = torch.softmax(relative_logits / temperature, dim=-1)
    if not torch.isfinite(probs).all().item():
        raise ValueError("IRA probability conversion produced non-finite probabilities")
    return probs.to(dtype=y0.dtype)


def official_ece(probs_2class, labels, n_bins: int = 10, eps: float = 1e-4) -> float:
    p = torch.as_tensor(np.asarray(probs_2class), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.int64)
    if p.ndim != 2:
        raise ValueError(f"probs must be (N,C), got {tuple(p.shape)}")
    p = p.clamp(eps, 1.0 - eps)
    try:
        from torchmetrics.classification import MulticlassCalibrationError

        metric = MulticlassCalibrationError(num_classes=int(p.shape[1]), n_bins=n_bins, norm="l1")
        return float(metric(p, y))
    except Exception:
        conf = p.max(dim=-1).values.clamp(1e-6, 1.0 - 1e-6)
        pred = p.argmax(dim=-1)
        correct = (pred == y).float()
        ece = torch.tensor(0.0)
        edges = torch.linspace(0.0, 1.0, n_bins + 1)
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            mask = (conf > lo) & (conf <= (hi + 1e-6 if i == n_bins - 1 else hi))
            if mask.any():
                ece = ece + (correct[mask].mean() - conf[mask].mean()).abs() * mask.float().mean()
        return float(ece)
