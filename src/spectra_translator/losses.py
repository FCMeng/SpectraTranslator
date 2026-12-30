from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def spectra_loss(pred: torch.Tensor, target: torch.Tensor, cfg: Dict[str, float]) -> torch.Tensor:
    mse_weight = float(cfg.get("mse_weight", 1.0))
    cosine_weight = float(cfg.get("cosine_weight", 0.0))
    peak_weight = float(cfg.get("peak_weight", 0.0))
    peak_power = float(cfg.get("peak_power", 1.0))
    cdf_weight = float(cfg.get("cdf_weight", 0.05))
    derivative_weight = float(cfg.get("derivative_weight", 0.02))
    smoothness_weight = float(cfg.get("smoothness_weight", 0.001))

    loss = pred.new_tensor(0.0)
    if mse_weight:
        loss = loss + mse_weight * F.mse_loss(pred, target)
    if cosine_weight:
        cosine_distance = 1.0 - F.cosine_similarity(pred, target, dim=1).mean()
        loss = loss + cosine_weight * cosine_distance
    if peak_weight:
        weights = 1.0 + peak_weight * torch.pow(torch.clamp(target, min=0.0), peak_power)
        loss = loss + F.mse_loss(pred * weights, target * weights)
    if cdf_weight:
        loss = loss + cdf_weight * cdf_loss(pred, target)
    if derivative_weight:
        loss = loss + derivative_weight * derivative_loss(pred, target)
    if smoothness_weight:
        loss = loss + smoothness_weight * smoothness_loss(pred)
    return loss


def cdf_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred_dist = _normalize_spectrum_mass(pred, eps)
    target_dist = _normalize_spectrum_mass(target, eps)
    return F.mse_loss(torch.cumsum(pred_dist, dim=1), torch.cumsum(target_dist, dim=1))


def derivative_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[1] < 2:
        return pred.new_tensor(0.0)
    return F.l1_loss(torch.diff(pred, dim=1), torch.diff(target, dim=1))


def smoothness_loss(pred: torch.Tensor) -> torch.Tensor:
    if pred.shape[1] < 3:
        return pred.new_tensor(0.0)
    curvature = pred[:, 2:] - 2.0 * pred[:, 1:-1] + pred[:, :-2]
    return torch.mean(curvature**2)


def _normalize_spectrum_mass(spectra: torch.Tensor, eps: float) -> torch.Tensor:
    nonnegative = torch.clamp(spectra, min=0.0)
    denom = nonnegative.sum(dim=1, keepdim=True).clamp_min(eps)
    return nonnegative / denom
