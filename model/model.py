"""
model.py — PotentialRefinementCNN architecture.

4-level residual U-Net with attention-gated skip connections.
Predicts a scalar potential residual over the electrostatic density field;
forces are recovered via finite differences (in C++ at deployment, or via
compute_conservative_forces() during training).

Input:  [B, 8, H, W]
  ch0   phi_lr_up_norm  — upsampled LR potential, z-scored
  ch1-5 density channels — log1p, blur2, blur8, blur24, spike_mask
  ch6   x_pos in [-1, 1]
  ch7   y_pos in [-1, 1]

Optional context:
  phi_lr_16  [B, 1, 16, 16] — full LR phi downsampled to bottleneck size,
             normalised with same stats as ch0. Injected additively after
             the bottleneck to provide global placement context. Pass None
             to disable (ablation baseline).

Output: [B, 1, H, W] — scalar potential residual phi_res.
  phi_full = phi_lr_up_norm + phi_res  (in normalised units)

Parameters: 12,535,396  (in_ch=8, base_ch=96)
Trained at: 512² grid, 128² patches, ISPD 2018 test1-6
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Physics utilities
# ============================================================

def compute_conservative_forces(phi: torch.Tensor, dx: float = 1.0) -> torch.Tensor:
    """
    F = -∇φ via central differences.
    phi: [B, 1, H, W]
    Returns forces [B, 2, H, W]:  ch0=forceX, ch1=forceY
    """
    B, C, H, W = phi.shape
    fx = torch.zeros_like(phi)
    fy = torch.zeros_like(phi)
    fx[:, :, 1:-1, :] = -(phi[:, :, 2:, :] - phi[:, :, :-2, :]) / (2 * dx)
    fy[:, :, :, 1:-1] = -(phi[:, :, :, 2:] - phi[:, :, :, :-2]) / (2 * dx)
    fx[:, :, 0, :]    = -(phi[:, :, 1, :]  - phi[:, :, 0, :])   / dx
    fx[:, :, -1, :]   = -(phi[:, :, -1, :] - phi[:, :, -2, :])  / dx
    fy[:, :, :, 0]    = -(phi[:, :, :, 1]  - phi[:, :, :, 0])   / dx
    fy[:, :, :, -1]   = -(phi[:, :, :, -1] - phi[:, :, :, -2])  / dx
    return torch.cat([fx, fy], dim=1)


def compute_laplacian(phi: torch.Tensor, dx: float = 1.0) -> torch.Tensor:
    """5-point stencil Laplacian. Returns [B, 1, H, W]."""
    lap = torch.zeros_like(phi)
    lap[:, :, 1:-1, 1:-1] = (
        phi[:, :, 2:, 1:-1] + phi[:, :, :-2, 1:-1] +
        phi[:, :, 1:-1, 2:] + phi[:, :, 1:-1, :-2] -
        4 * phi[:, :, 1:-1, 1:-1]
    ) / (dx ** 2)
    return lap


# ============================================================
# Density preprocessing
# ============================================================

def gaussian_blur_torch(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Separable Gaussian blur on [1, 1, H, W].
    Kernel radius = ceil(3*sigma), clamped so padding < spatial dim.
    """
    min_dim = min(x.shape[2], x.shape[3])
    max_radius = max(1, min_dim // 2 - 1)
    radius = min(math.ceil(3 * sigma), max_radius)
    ks = 2 * radius + 1
    coords = torch.arange(ks, dtype=torch.float32, device=x.device) - radius
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    pad = radius
    out = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    out = F.conv2d(out, kernel_1d.view(1, 1, 1, ks))
    out = F.pad(out, (0, 0, pad, pad), mode="reflect")
    out = F.conv2d(out, kernel_1d.view(1, 1, ks, 1))
    return out


def build_density_channels(rho: np.ndarray) -> np.ndarray:
    """
    Convert raw density grid [H, W] into 5 channels [5, H, W].

    ch0  log1p(rho / p95)  z-scored          — adaptive log compression
    ch1  gaussian blur σ=2  on ch0            — fine local context
    ch2  gaussian blur σ=8  on ch0            — medium context
    ch3  gaussian blur σ=24 on ch0            — coarse global shape
    ch4  (rho > p90).float()                  — explicit spike map

    Scale = 1/p95 so the 95th-percentile maps to log1p(1) ≈ 0.693,
    giving a compact and consistent output range across designs.
    """
    eps = 1e-9
    p95 = float(np.percentile(rho, 95)) + eps
    p90 = float(np.percentile(rho, 90))

    rho_log = np.log1p(np.maximum(rho, 0.0) / p95).astype(np.float32)
    mu = rho_log.mean()
    sd = rho_log.std() + eps
    rho_log_norm = (rho_log - mu) / sd

    t = torch.from_numpy(rho_log_norm)[None, None]
    blur2  = gaussian_blur_torch(t, sigma=2.0)[0, 0].numpy()
    blur8  = gaussian_blur_torch(t, sigma=8.0)[0, 0].numpy()
    blur24 = gaussian_blur_torch(t, sigma=24.0)[0, 0].numpy()
    spike_mask = (rho > p90).astype(np.float32)

    return np.stack([rho_log_norm, blur2, blur8, blur24, spike_mask], axis=0)


# ============================================================
# Building blocks
# ============================================================

class ResBlock(nn.Module):
    def __init__(self, ch: int, groups: int = 16):
        super().__init__()
        groups = min(groups, ch)
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(groups, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(groups, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class AttentionGate(nn.Module):
    """
    Soft attention gate on skip connections (Oktay et al., 2018).

    In sparse density fields, most bins are near-zero. Without gating,
    the decoder receives uninformative skip features from empty regions.
    The gate suppresses those regions, focusing refinement on dense areas.

    g = decoder signal (coarser, gating tensor)
    x = encoder skip  (finer, to be filtered)
    """
    def __init__(self, x_ch: int, g_ch: int, inter_ch: int = None):
        super().__init__()
        if inter_ch is None:
            inter_ch = x_ch // 2
        self.Wx  = nn.Conv2d(x_ch,    inter_ch, 1, bias=False)
        self.Wg  = nn.Conv2d(g_ch,    inter_ch, 1, bias=False)
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.Sigmoid())
        self.norm = nn.GroupNorm(1, x_ch)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)
        alpha = self.psi(F.silu(self.Wx(x) + self.Wg(g)))
        return self.norm(x * alpha)


# ============================================================
# Main network
# ============================================================

class PotentialRefinementCNN(nn.Module):
    """
    4-level U-Net with attention-gated skip connections.

    For a 128×128 patch the encoder bottleneck is 16×16 — enough to
    model long-range density correlations that shallower networks miss.

    Default: in_ch=8, base_ch=96 → 12,535,396 parameters.

    phi_lr_16: optional [B, 1, 16, 16] — the entire LR potential field
    downsampled to bottleneck size, normalised with same stats as ch0.
    Injected additively after the bottleneck to provide global phi context.
    Pass None to disable (ablation baseline).
    """

    def __init__(self, in_ch: int = 8, base_ch: int = 96):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 4

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, 7, padding=3),
            nn.GroupNorm(min(16, c1), c1),
            nn.SiLU(),
        )

        # Encoder
        self.enc1  = nn.Sequential(ResBlock(c1), ResBlock(c1))
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)

        self.enc2  = nn.Sequential(ResBlock(c2), ResBlock(c2))
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)

        self.enc3  = nn.Sequential(ResBlock(c3), ResBlock(c3))
        self.down3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1)

        # Bottleneck (16×16 for 128-patch input)
        self.bottleneck = nn.Sequential(ResBlock(c4), ResBlock(c4), ResBlock(c4))

        # Global phi_lr context injection at bottleneck
        # phi_lr_16 [B,1,16,16] → same channel count as bottleneck → additive
        # Overhead: ~0.01% of forward pass.
        self.phi_lr_embed = nn.Sequential(
            nn.Conv2d(1, c4, 3, padding=1),
            nn.GroupNorm(min(16, c4), c4),
            nn.SiLU(),
        )
        # Initialise near-zero so injection starts as identity
        nn.init.normal_(self.phi_lr_embed[0].weight, std=0.01)
        nn.init.zeros_(self.phi_lr_embed[0].bias)

        # Decoder level 3: c4 → c3
        self.attn3 = AttentionGate(c3, c4)
        self.up3   = nn.ConvTranspose2d(c4, c3, 4, stride=2, padding=1)
        self.dec3  = nn.Sequential(
            nn.Conv2d(c3 * 2, c3, 3, padding=1),
            nn.GroupNorm(min(16, c3), c3), nn.SiLU(), ResBlock(c3),
        )

        # Decoder level 2: c3 → c2
        self.attn2 = AttentionGate(c2, c3)
        self.up2   = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
        self.dec2  = nn.Sequential(
            nn.Conv2d(c2 * 2, c2, 3, padding=1),
            nn.GroupNorm(min(16, c2), c2), nn.SiLU(), ResBlock(c2),
        )

        # Decoder level 1: c2 → c1
        self.attn1 = AttentionGate(c1, c2)
        self.up1   = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.dec1  = nn.Sequential(
            nn.Conv2d(c1 * 2, c1, 3, padding=1),
            nn.GroupNorm(min(16, c1), c1), nn.SiLU(), ResBlock(c1),
        )

        # Output head: predict residual potential (scalar)
        self.head = nn.Conv2d(c1, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        x: torch.Tensor,
        phi_lr_16: torch.Tensor = None,
        return_forces: bool = False,
    ) -> torch.Tensor:
        """
        x:          [B, 8, H, W]
        phi_lr_16:  [B, 1, 16, 16] optional global context
        return_forces: if True, also return force tensor [B, 2, H, W]
        """
        h0  = self.stem(x)
        h1  = self.enc1(h0)
        h1d = self.down1(h1)

        h2  = self.enc2(h1d)
        h2d = self.down2(h2)

        h3  = self.enc3(h2d)
        h3d = self.down3(h3)

        hb = self.bottleneck(h3d)

        if phi_lr_16 is not None:
            hb = hb + self.phi_lr_embed(phi_lr_16)

        h3u  = self.up3(hb)
        h3g  = self.attn3(h3, hb)
        h3dc = self.dec3(torch.cat([h3u, h3g], dim=1))

        h2u  = self.up2(h3dc)
        h2g  = self.attn2(h2, h3dc)
        h2dc = self.dec2(torch.cat([h2u, h2g], dim=1))

        h1u  = self.up1(h2dc)
        h1g  = self.attn1(h1, h2dc)
        h1dc = self.dec1(torch.cat([h1u, h1g], dim=1))

        phi_res = self.head(h1dc)

        if not return_forces:
            return phi_res

        phi_full = x[:, 0:1] + phi_res
        forces   = compute_conservative_forces(phi_full)
        return phi_res, forces
