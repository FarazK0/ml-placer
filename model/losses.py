"""
losses.py — Training loss functions for PotentialRefinementCNN.

density_weighted_loss() is the primary training objective. It combines:
  - Spike-weighted potential MSE
  - Force MSE (with GT force support when available)
  - Force direction loss (masked to meaningful-magnitude regions)
  - Poisson residual penalty (with optional curriculum calibration)
  - Smoothness regularisation on the residual

All terms are documented with the design rationale from the dissertation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import compute_conservative_forces, compute_laplacian


# ============================================================
# Metrics
# ============================================================

def compute_total_variation(x: torch.Tensor) -> torch.Tensor:
    tv_h = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
    tv_w = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
    return tv_h + tv_w


def force_cosine_similarity(phi_pred: torch.Tensor, phi_gt: torch.Tensor, dx: float = 1.0) -> float:
    """
    Mean cosine similarity between predicted and GT force vectors.
    Range [-1, 1]; target > 0.95 for placement safety.
    phi_pred, phi_gt: [B, 1, H, W]
    """
    F_pred = compute_conservative_forces(phi_pred, dx)
    F_gt   = compute_conservative_forces(phi_gt,   dx)
    cos = F.cosine_similarity(
        F_pred.view(F_pred.shape[0], 2, -1),
        F_gt.view(F_gt.shape[0],   2, -1),
        dim=1,
    )  # [B, H*W]
    return cos.mean().item()


def relative_l2_error(pred: torch.Tensor, target: torch.Tensor,
                      eps: float = 1e-8, remove_mean: bool = False) -> float:
    if remove_mean:
        pred   = pred   - pred.mean(dim=(2, 3), keepdim=True)
        target = target - target.mean(dim=(2, 3), keepdim=True)
    num   = torch.norm(pred - target, p=2, dim=(1, 2, 3))
    denom = torch.norm(target, p=2, dim=(1, 2, 3))
    return (num / torch.clamp(denom, min=eps)).mean().item()


def relative_l2_accuracy(pred: torch.Tensor, target: torch.Tensor, **kw) -> float:
    return 100.0 * (1.0 - relative_l2_error(pred, target, **kw))


# ============================================================
# Direction loss
# ============================================================

def force_direction_loss(
    F_pred: torch.Tensor,
    F_gt:   torch.Tensor,
    weight: torch.Tensor = None,
    eps:    float = 1e-8,
) -> torch.Tensor:
    """
    1 - cosine similarity, averaged over spatial locations.
    F_pred, F_gt: [B, 2, H, W]
    weight:       [B, 1, H, W] or None
    """
    dot    = (F_pred * F_gt).sum(dim=1, keepdim=True)
    n_pred = torch.sqrt((F_pred ** 2).sum(dim=1, keepdim=True) + eps)
    n_gt   = torch.sqrt((F_gt   ** 2).sum(dim=1, keepdim=True) + eps)
    cos    = dot / (n_pred * n_gt + eps)
    loss   = 1.0 - cos
    if weight is not None:
        return (loss * weight).sum() / (weight.sum() + eps)
    return loss.mean()


# ============================================================
# Primary training loss
# ============================================================

def density_weighted_loss(
    phi_res_pred:     torch.Tensor,        # [B, 1, H, W]
    phi_lr_up_norm:   torch.Tensor,        # [B, 1, H, W]  ch0 of input
    phi_hr_gt_norm:   torch.Tensor,        # [B, 1, H, W]  target
    rho_norm:         torch.Tensor,        # [B, 1, H, W]  density ch0
    spike_mask:       torch.Tensor,        # [B, 1, H, W]  binary
    dx:               float = 1.0,
    lambda_coef:      float = 1.0,
    poisson_calibrate: bool = False,
    weights:          dict  = None,
    spike_penalty:    float = 4.0,
    gt_forces:        torch.Tensor = None, # [B, 2, H, W] pre-computed GT forces
    force_mag_beta:   float = 1.0,
    force_mag_thresh: float = 0.10,
    tgt_scale:        torch.Tensor = None, # [B] per-sample residual std
):
    """
    Density-aware multi-objective loss.

    Terms:
      potential       Spike-weighted MSE between phi_pred and phi_hr_gt
      gradient        Force MSE (spike+magnitude weighted), with GT forces
                      when available
      force_direction 1 - cosine_similarity, masked to high-magnitude regions
      poisson         Laplacian residual penalty; calibrated when
                      poisson_calibrate=True to be resolution-invariant
      smoothness      Total variation on the residual

    tgt_scale:
      Per-patch residual std (in input units). When given, potential and
      force terms are divided by tgt_scale² so the loss is order-1 regardless
      of the HR/LR grid ratio. None → legacy behaviour (512² baseline).

    poisson_calibrate:
      When True, replaces the fixed lambda_coef with a per-batch least-squares
      scalar and normalises the residual by |lap| RMS, making the Poisson term
      resolution-invariant and sensitive to shape mismatch rather than scale.
    """
    if weights is None:
        weights = {}
    weights = {
        "potential":       weights.get("potential",       1.0),
        "gradient":        weights.get("gradient",        0.5),
        "force_direction": weights.get("force_direction", 0.05),
        "poisson":         weights.get("poisson",         1.0),
        "smoothness":      weights.get("smoothness",      0.001),
    }

    phi_pred = phi_lr_up_norm + phi_res_pred

    # Per-sample target rescale — keeps loss order-1 across grid ratios
    if tgt_scale is not None:
        ts = tgt_scale.reshape(-1, 1, 1, 1).to(phi_pred.dtype)
        inv_var = 1.0 / (ts ** 2 + 1e-12)
    else:
        inv_var = 1.0

    # Spike-weighted spatial importance
    w = 1.0 + spike_penalty * spike_mask                               # [B,1,H,W]

    # 1. Potential MSE
    loss_potential = ((phi_pred - phi_hr_gt_norm) ** 2 * w * inv_var).mean()

    # 2. Forces
    F_pred = compute_conservative_forces(phi_pred, dx)                 # [B,2,H,W]
    F_gt   = gt_forces if gt_forces is not None else compute_conservative_forces(phi_hr_gt_norm, dx)

    F_gt_mag      = torch.sqrt((F_gt ** 2).sum(dim=1, keepdim=True) + 1e-8)
    F_gt_mag_mean = F_gt_mag.mean(dim=(2, 3), keepdim=True) + 1e-8
    F_gt_mag_norm = F_gt_mag / F_gt_mag_mean

    w_force_scalar = w * (1.0 + force_mag_beta * F_gt_mag_norm)       # [B,1,H,W]
    w_force        = w_force_scalar.repeat(1, 2, 1, 1)                # [B,2,H,W]

    # 3. Force MSE
    loss_gradient = ((F_pred - F_gt) ** 2 * w_force * inv_var).mean()

    # 4. Force direction (masked to meaningful-magnitude regions)
    dir_mask = (F_gt_mag > (force_mag_thresh * F_gt_mag_mean)).float()
    w_dir    = w_force_scalar * dir_mask
    loss_force_direction = force_direction_loss(F_pred, F_gt, weight=w_dir)

    # 5. Poisson residual
    # phi is in normalised units; a fixed lambda_coef is resolution-dependent.
    # When poisson_calibrate is on:
    #   (a) lambda* = -<lap,rho>/<rho,rho>  — least-squares scalar
    #   (b) normalise residual by |lap| RMS  — amplitude invariance
    # Result: a relative Poisson residual comparable across grid sizes.
    lap = compute_laplacian(phi_pred, dx)
    if poisson_calibrate:
        with torch.no_grad():
            num     = (lap * rho_norm).sum(dim=(1, 2, 3))
            den     = (rho_norm * rho_norm).sum(dim=(1, 2, 3)) + 1e-8
            lam     = (-num / den).reshape(-1, 1, 1, 1)
            lap_rms = lap.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-6
        loss_poisson = (((lap + lam * rho_norm) / lap_rms) ** 2).mean()
    else:
        loss_poisson = F.mse_loss(lap, -lambda_coef * rho_norm)

    # 6. Smoothness on residual
    loss_smooth = compute_total_variation(phi_res_pred)

    total = (
        weights["potential"]       * loss_potential +
        weights["gradient"]        * loss_gradient +
        weights["force_direction"] * loss_force_direction +
        weights["poisson"]         * loss_poisson +
        weights["smoothness"]      * loss_smooth
    )

    return total, {
        "potential_mse":   loss_potential.item(),
        "gradient_mse":    loss_gradient.item(),
        "force_direction": loss_force_direction.item(),
        "poisson":         loss_poisson.item(),
        "smoothness":      loss_smooth.item(),
        "total":           total.item(),
    }
