"""
dataset_from_manifest.py
========================
Dataset and DataLoader factory that reads directly from the manifest.csv
+ pre-processed .npz snapshot files.

Replaces preprocess_data.py entirely for this data layout.

NPZ keys per snapshot:
    rho      [512, 512] float32  — cell density
    phi      [512, 512] float32  — HR electrostatic potential (ground truth)
    force_x  [512, 512] float32  — HR force x (ground truth, already computed)
    force_y  [512, 512] float32  — HR force y (ground truth, already computed)
    phi_lr   [256, 256] float32  — LR potential (coarse FFT solve)
    meta     str                 — ignored

Manifest columns:
    snap_name, run, design, utilisation, grid_size, iter,
    overflow, path, status

Usage in Colab
--------------
from dataset_from_manifest import make_loaders_from_manifest

train_loaders, val_loaders = make_loaders_from_manifest(
    manifest_path = "/content/drive/MyDrive/preprocessed2/manifest.csv",
    drive_root    = "/content/drive/MyDrive",
    val_designs   = ["ispd18_test1"],   # held-out designs
    patch_size    = 128,
    batch_size    = 16,
)
"""

import os
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ── density preprocessing (same as train_density_solver_v2.py) ───────────────

def _gaussian_blur_torch(x: torch.Tensor, sigma: float) -> torch.Tensor:
    min_dim   = min(x.shape[2], x.shape[3])
    max_radius = max(1, min_dim // 2 - 1)
    radius    = min(math.ceil(3 * sigma), max_radius)
    ks        = 2 * radius + 1
    coords    = torch.arange(ks, dtype=torch.float32, device=x.device) - radius
    k         = torch.exp(-0.5 * (coords / sigma) ** 2)
    k         = k / k.sum()
    out = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    out = F.conv2d(out, k.view(1, 1, 1, ks))
    out = F.pad(out, (0, 0, radius, radius), mode="reflect")
    out = F.conv2d(out, k.view(1, 1, ks, 1))
    return out


def build_density_channels(rho: np.ndarray) -> np.ndarray:
    """
    Convert [H, W] raw density to [5, H, W] feature channels.
    ch0  log1p(rho / p95)  z-scored
    ch1  gaussian blur σ=2 on ch0
    ch2  gaussian blur σ=8 on ch0
    ch3  gaussian blur σ=24 on ch0
    ch4  spike mask: (rho > p90).float()
    """
    eps = 1e-9
    p95 = float(np.percentile(rho, 95)) + eps
    p90 = float(np.percentile(rho, 90))

    rho_log  = np.log1p(rho / p95).astype(np.float32)
    mu, sd   = rho_log.mean(), rho_log.std() + eps
    rho_norm = (rho_log - mu) / sd

    t   = torch.from_numpy(rho_norm)[None, None]
    b2  = _gaussian_blur_torch(t, 2.0)[0, 0].numpy()
    b8  = _gaussian_blur_torch(t, 8.0)[0, 0].numpy()
    b24 = _gaussian_blur_torch(t, 24.0)[0, 0].numpy()
    spike = (rho > p90).astype(np.float32)

    return np.stack([rho_norm, b2, b8, b24, spike], axis=0)  # [5, H, W]


# ── dataset ───────────────────────────────────────────────────────────────────

class SnapshotDataset(Dataset):
    """
    Loads snapshots from .npz files listed in a manifest CSV.

    Each __getitem__ returns a dict with:
        input       [8, patch, patch]  float32   model input tensor
        phi_hr      [1, patch, patch]  float32   normalised HR potential (target)
        phi_lr      [1, patch, patch]  float32   normalised upsampled LR potential
        spike_mask  [1, patch, patch]  float32   binary spike indicator
        phi_lr_16   [1, 16, 16]        float32   full LR phi at bottleneck size
        force_x     [1, patch, patch]  float32   normalised GT force x
        force_y     [1, patch, patch]  float32   normalised GT force y
        overflow    float32            scalar     Nesterov overflow at this iter
        snap_name   str                           for debugging / logging
    """

    def __init__(
        self,
        rows: pd.DataFrame,        # subset of manifest, already filtered
        drive_root: str,
        patch_size: int = 128,
        train: bool = True,
    ):
        self.rows       = rows.reset_index(drop=True)
        self.drive_root = Path(drive_root)
        self.patch_size = patch_size
        self.train      = train

    def __len__(self):
        return len(self.rows)

    def _safe_patch(self, field: np.ndarray, i: int, j: int, ph: int) -> np.ndarray:
        H, W  = field.shape
        patch = field[i:min(i+ph,H), j:min(j+ph,W)]
        dh, dw = ph - patch.shape[0], ph - patch.shape[1]
        if dh > 0 or dw > 0:
            patch = np.pad(patch, ((0,dh),(0,dw)), mode="edge")
        return patch

    def __getitem__(self, idx: int) -> dict:
        row  = self.rows.iloc[idx]
        path = self.drive_root / row["path"]

        npz     = np.load(str(path))
        rho_hr  = npz["rho"]      # [512, 512]
        phi_hr  = npz["phi"]      # [512, 512]
        fx_hr   = npz["force_x"]  # [512, 512]
        fy_hr   = npz["force_y"]  # [512, 512]
        phi_lr  = npz["phi_lr"]   # [256, 256]

        H = rho_hr.shape[0]
        ph = self.patch_size

        # ── global stats (computed on full grid, before cropping) ─────────
        phi_lr_mean = float(phi_lr.mean())
        phi_lr_std  = float(phi_lr.std()) + 1e-6

        # Force normalisation — normalise by phi_lr_std so forces stay on
        # the same scale as the potential.  Consistent with F = -∇phi.
        force_scale = phi_lr_std

        # ── upsample LR phi to HR ─────────────────────────────────────────
        phi_lr_up = F.interpolate(
            torch.from_numpy(phi_lr)[None, None].float(),
            size=(H, H), mode="bilinear", align_corners=False
        )[0, 0].numpy()

        # ── density channels ──────────────────────────────────────────────
        rho_chans = build_density_channels(rho_hr)    # [5, H, W]
        spike_mask_full = rho_chans[4:5]              # [1, H, W]

        # ── phi_lr_16: entire LR phi at bottleneck spatial size ───────────
        bn_size = ph // 8   # 16 for ph=128
        pool_k  = phi_lr.shape[0] // bn_size           # 256//16 = 16
        phi_lr_16 = F.avg_pool2d(
            torch.from_numpy(phi_lr)[None, None].float(),
            kernel_size=pool_k, stride=pool_k
        )   # [1, 1, 16, 16]
        phi_lr_16 = ((phi_lr_16 - phi_lr_mean) / phi_lr_std).squeeze(0)  # [1, 16, 16]

        # ── coordinate grid ───────────────────────────────────────────────
        if H > ph:
            if self.train:
                i = np.random.randint(0, H - ph + 1)
                j = np.random.randint(0, H - ph + 1)
            else:
                i = (H - ph) // 2
                j = (H - ph) // 2
        else:
            i, j = 0, 0

        xs = 2.0 * ((np.arange(i, i+ph) + 0.5) / H) - 1.0
        ys = 2.0 * ((np.arange(j, j+ph) + 0.5) / H) - 1.0
        xg, yg = np.meshgrid(xs, ys, indexing="ij")

        # ── crop all fields ───────────────────────────────────────────────
        phi_lr_patch  = self._safe_patch(phi_lr_up, i, j, ph)
        phi_hr_patch  = self._safe_patch(phi_hr,    i, j, ph)
        fx_patch      = self._safe_patch(fx_hr,     i, j, ph)
        fy_patch      = self._safe_patch(fy_hr,     i, j, ph)
        rho_patches   = np.stack([
            self._safe_patch(rho_chans[c], i, j, ph) for c in range(5)
        ], axis=0)
        spike_patch   = rho_patches[4:5]   # [1, ph, ph]

        # ── normalise ─────────────────────────────────────────────────────
        phi_lr_norm = (phi_lr_patch - phi_lr_mean) / phi_lr_std
        phi_hr_norm = (phi_hr_patch - phi_lr_mean) / phi_lr_std
        fx_norm     = fx_patch / force_scale
        fy_norm     = fy_patch / force_scale

        # ── stack input [8, ph, ph] ───────────────────────────────────────
        x = np.concatenate([
            phi_lr_norm[None],   # ch0  upsampled LR potential
            rho_patches,         # ch1-5 density channels
            xg[None].astype(np.float32),  # ch6 x_pos
            yg[None].astype(np.float32),  # ch7 y_pos
        ], axis=0)

        return {
            "input":      torch.from_numpy(x).float(),
            "phi_hr":     torch.from_numpy(phi_hr_norm[None]).float(),
            "phi_lr":     torch.from_numpy(phi_lr_norm[None]).float(),
            "spike_mask": torch.from_numpy(spike_patch).float(),
            "phi_lr_16":  phi_lr_16.float(),
            "force_x":    torch.from_numpy(fx_norm[None]).float(),
            "force_y":    torch.from_numpy(fy_norm[None]).float(),
            "overflow":   torch.tensor(float(row["overflow"]), dtype=torch.float32),
            "snap_name":  row["snap_name"],
        }


# ── loader factory ────────────────────────────────────────────────────────────

def make_loaders_from_manifest(
    manifest_path: str,
    drive_root:    str,
    val_designs:   list[str] | None = None,
    grid_size:     int   = 512,
    patch_size:    int   = 128,
    batch_size:    int   = 16,
    num_workers:   int   = 4,
    val_fraction:  float = 0.20,
) -> tuple[dict, dict]:
    """
    Build train and val DataLoaders from manifest.csv.

    All ok snapshots are included. The overflow column is passed through
    the batch so train_epoch can scale each sample's loss contribution by
    (1 - overflow)^1.5 — keeping the model exposed to spiky early-iteration
    density distributions while ensuring the gradient signal is dominated
    by the convergence phase where accuracy actually matters.

    Overflow weighting rationale
    ----------------------------
    At overflow=0.988 (iter 0): rho_max/mean ≈ 268×, phi span ≈ 1884.
    At overflow=0.101 (iter 495): rho_max/mean ≈ 2×, phi std = 0.21.

    Hard-filtering early snapshots would mean the model never sees extreme
    density spikes, making it fragile when deployed at overflow 0.40-0.60
    where rho spikes can still reach 50-85× mean. Instead, all snapshots
    are kept and the per-sample loss weight = max(0.02, (1-overflow)^1.5)
    means:
      overflow=0.988 → weight 0.02  (exposed to spikes, minimal gradient)
      overflow=0.580 → weight 0.27  (spike handling learned moderately)
      overflow=0.200 → weight 0.51  (accuracy matters, strong gradient)
      overflow=0.101 → weight 0.85  (fine detail, strongest signal)

    No WeightedRandomSampler needed — uniform sampling across all snapshots
    with the per-sample loss scaling achieves the right emphasis.
    """
    df = pd.read_csv(manifest_path)
    df = df[(df["status"] == "ok") & (df["grid_size"] == grid_size)].copy()
    if len(df) == 0:
        raise ValueError(
            f"No rows with status=ok and grid_size={grid_size} in {manifest_path}"
        )

    designs = sorted(df["design"].unique())
    iters   = sorted(df["iter"].unique())
    print(f"Manifest: {len(df)} snapshots | {len(designs)} designs | "
          f"{len(iters)} iters ({iters[0]}–{iters[-1]})")
    print(f"Overflow: {df['overflow'].min():.3f} – {df['overflow'].max():.3f}")
    print(f"All snapshots kept — overflow weighting applied in loss, not sampling")

    if val_designs is None:
        n_val   = max(1, int(len(designs) * val_fraction))
        val_set = set(designs[-n_val:])
    else:
        val_set = set(val_designs)

    train_set = set(designs) - val_set
    print(f"\nTrain designs ({len(train_set)}): {sorted(train_set)}")
    print(f"Val   designs ({len(val_set)}):   {sorted(val_set)}")

    train_df = df[df["design"].isin(train_set)].reset_index(drop=True)
    val_df   = df[df["design"].isin(val_set)].reset_index(drop=True)
    print(f"Train: {len(train_df)} snapshots  |  Val: {len(val_df)} snapshots")
    print(f"Batches/epoch (bs={batch_size}): {len(train_df)//batch_size}")

    train_ds = SnapshotDataset(train_df, drive_root, patch_size=patch_size, train=True)
    val_ds   = SnapshotDataset(val_df,   drive_root, patch_size=patch_size, train=False)

    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin, drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin, drop_last=False,
        persistent_workers=(num_workers > 0),
    )

    return {grid_size: train_loader}, {grid_size: val_loader}
    """
    Build train and val DataLoaders from manifest.csv.

    Args:
        manifest_path            : path to manifest.csv
        drive_root               : prefix for the `path` column
        val_designs              : designs held out for validation
        grid_size                : filter to this HR grid size (default 512)
        patch_size               : spatial patch size (default 128)
        batch_size               : samples per batch (default 16)
        num_workers              : DataLoader workers (default 4)
        val_fraction             : fraction of designs for val when val_designs=None
        max_overflow             : ONLY train on snapshots with overflow ≤ this
                                   value. Default 0.60. Snapshots above this are
                                   handled by FFT at deployment — no need to train
                                   the model on them.
        overflow_weighting       : within the filtered set, boost snapshots with
                                   higher overflow (harder, but below max threshold)
        high_overflow_boost      : multiplier for high-overflow snapshots (default 2×)
        high_overflow_threshold  : overflow above this (but ≤ max_overflow) gets boost

    Deployment / training alignment
    --------------------------------
    The ML solver is only invoked at low overflow (convergence phase). Above a
    switching threshold (typically 0.60), the existing FFT LR solve is used
    directly — cells just need to be pushed apart and any reasonable force field
    works. There is no benefit training on those snapshots; it only pollutes the
    loss with easy cases the model trivially solves with near-zero output.

    By filtering to max_overflow=0.60, you train only on the regime where the
    ML solver will actually be called. This makes the learning problem
    well-conditioned: phi variation is moderate (not the 1884-unit span at
    overflow=0.99), residuals are meaningful, and accuracy matters.

    Within the filtered set, snapshots near the top of the overflow range
    (0.40–0.60) still have larger residuals than near-convergence snapshots
    (0.10–0.20), so a mild boost via overflow_weighting keeps the harder
    cases well-represented.

    Suggested TCL deployment:
        # above switching threshold: use FFT
        if { [get_overflow] > 0.6 } {
            global_placement -density 0.7 -bin_grid_count 512 -bin_grid_count_2 256
        } else {
            global_placement -density 0.7 -bin_grid_count 512 -bin_grid_count_2 256 \\
                -use_ml_solver -ml_model_path /path/to/density_solver_512.pt \\
                -ml_lr_divisor 2
        }
    """
    from torch.utils.data import WeightedRandomSampler

    df = pd.read_csv(manifest_path)
    df = df[(df["status"] == "ok") & (df["grid_size"] == grid_size)].copy()
    if len(df) == 0:
        raise ValueError(
            f"No rows with status=ok and grid_size={grid_size} in {manifest_path}"
        )

    # ── filter to deployment-relevant overflow range ──────────────────
    full_n = len(df)
    df = df[df["overflow"] <= max_overflow].copy()
    dropped = full_n - len(df)
    print(f"Manifest: {full_n} total snapshots")
    print(f"  Filtered to overflow ≤ {max_overflow}: {len(df)} kept, {dropped} dropped "
          f"(handled by FFT at deployment)")

    designs = sorted(df["design"].unique())
    iters   = sorted(df["iter"].unique())
    print(f"  {len(designs)} designs | iters {iters[0]}–{iters[-1]}")
    print(f"  Overflow: {df['overflow'].min():.3f} – {df['overflow'].max():.3f}")

    # ── train/val split ───────────────────────────────────────────────
    if val_designs is None:
        n_val   = max(1, int(len(designs) * val_fraction))
        val_set = set(designs[-n_val:])
    else:
        val_set = set(val_designs)

    train_set = set(designs) - val_set
    print(f"\nTrain designs ({len(train_set)}): {sorted(train_set)}")
    print(f"Val   designs ({len(val_set)}):   {sorted(val_set)}")

    train_df = df[df["design"].isin(train_set)].reset_index(drop=True)
    val_df   = df[df["design"].isin(val_set)].reset_index(drop=True)

    high_ov_n = (train_df["overflow"] >= high_overflow_threshold).sum()
    print(f"\nTrain: {len(train_df)} snapshots  "
          f"({high_ov_n} with overflow ≥ {high_overflow_threshold}, "
          f"{len(train_df)-high_ov_n} lower)")
    print(f"Val:   {len(val_df)} snapshots")
    print(f"Batches/epoch (bs={batch_size}): {len(train_df)//batch_size}")

    train_ds = SnapshotDataset(train_df, drive_root, patch_size=patch_size, train=True)
    val_ds   = SnapshotDataset(val_df,   drive_root, patch_size=patch_size, train=False)

    pin = torch.cuda.is_available()

    # ── within-range overflow weighting ──────────────────────────────
    if overflow_weighting and high_ov_n > 0:
        weights = np.where(
            train_df["overflow"].values >= high_overflow_threshold,
            high_overflow_boost, 1.0
        ).astype(np.float64)
        high_draw_frac = (high_ov_n * high_overflow_boost) / weights.sum()
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(weights).float(),
            num_samples=len(train_ds), replacement=True,
        )
        print(f"\nOverflow weighting ON  "
              f"(boost={high_overflow_boost}× for overflow ≥ {high_overflow_threshold})")
        print(f"  Higher-overflow draws: {high_draw_frac*100:.0f}%  "
              f"lower-overflow draws: {(1-high_draw_frac)*100:.0f}%")
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=pin, drop_last=True,
            persistent_workers=(num_workers > 0),
        )
    else:
        print("\nOverflow weighting OFF (or no high-overflow samples in range)")
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin, drop_last=True,
            persistent_workers=(num_workers > 0),
        )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin, drop_last=False,
        persistent_workers=(num_workers > 0),
    )

    return {grid_size: train_loader}, {grid_size: val_loader}
    """
    Build train and val DataLoaders from manifest.csv.

    Args:
        manifest_path            : path to manifest.csv
        drive_root               : prefix for the `path` column
        val_designs              : designs held out for validation
        grid_size                : filter to this HR grid size (default 512)
        patch_size               : spatial patch size (default 128)
        batch_size               : samples per batch (default 16)
        num_workers              : DataLoader workers (default 4)
        val_fraction             : fraction of designs for val when val_designs=None
        overflow_weighting       : use WeightedRandomSampler (default True)
        high_overflow_boost      : sampling weight multiplier for snapshots
                                   ABOVE high_overflow_threshold (default 3×)
        high_overflow_threshold  : overflow above this gets the boost (default 0.50)

    Overflow weighting rationale
    ----------------------------
    Counter-intuitively, early placement iterations (high overflow ~0.99) are
    the hard and critical ones — not late iterations.

    At high overflow: rho peak/mean ≈ 269×, phi span ≈ 1884 units,
    large residual. These are hard to learn and critical: if the model
    fails here, placement diverges immediately.

    At low overflow: rho peak/mean ≈ 2×, phi std ≈ 0.21, residual ≈ 0.16.
    The potential is nearly flat — the model can output near-zero and look
    accurate. These are trivially easy and not where the model earns its keep.

    Without weighting, ~18% of snapshots are high-overflow (iters 0–80).
    With 3× boost, they represent ~37% of training draws — preventing
    the model from fitting only the easy late-iteration regime.
    """
    from torch.utils.data import WeightedRandomSampler

    df = pd.read_csv(manifest_path)
    df = df[(df["status"] == "ok") & (df["grid_size"] == grid_size)].copy()
    if len(df) == 0:
        raise ValueError(
            f"No rows with status=ok and grid_size={grid_size} in {manifest_path}"
        )

    designs = sorted(df["design"].unique())
    iters   = sorted(df["iter"].unique())
    print(f"Manifest: {len(df)} snapshots | {len(designs)} designs | "
          f"{len(iters)} iters ({iters[0]}–{iters[-1]})")
    print(f"Overflow: {df['overflow'].min():.3f} – {df['overflow'].max():.3f}")
    print(f"Snapshots/design: {len(df)/len(designs):.1f}")

    if val_designs is None:
        n_val   = max(1, int(len(designs) * val_fraction))
        val_set = set(designs[-n_val:])
    else:
        val_set = set(val_designs)

    train_set = set(designs) - val_set
    print(f"Train designs ({len(train_set)}): {sorted(train_set)}")
    print(f"Val   designs ({len(val_set)}):   {sorted(val_set)}")

    train_df = df[df["design"].isin(train_set)].reset_index(drop=True)
    val_df   = df[df["design"].isin(val_set)].reset_index(drop=True)

    high_ov_train = (train_df["overflow"] >= high_overflow_threshold).sum()
    print(f"\nTrain: {len(train_df)} snapshots  "
          f"({high_ov_train} high-overflow ≥{high_overflow_threshold}, "
          f"{len(train_df)-high_ov_train} low-overflow)")
    print(f"Val:   {len(val_df)} snapshots")

    train_ds = SnapshotDataset(train_df, drive_root, patch_size=patch_size, train=True)
    val_ds   = SnapshotDataset(val_df,   drive_root, patch_size=patch_size, train=False)

    pin = torch.cuda.is_available()

    if overflow_weighting:
        # Boost high-overflow (early, hard) snapshots
        weights = np.where(
            train_df["overflow"].values >= high_overflow_threshold,
            high_overflow_boost,
            1.0,
        ).astype(np.float64)

        high_n  = (weights == high_overflow_boost).sum()
        low_n   = (weights == 1.0).sum()
        high_eff_frac = (high_n * high_overflow_boost) / weights.sum()

        sampler = WeightedRandomSampler(
            weights     = torch.from_numpy(weights).float(),
            num_samples = len(train_ds),
            replacement = True,
        )
        print(f"\nOverflow weighting ON  "
              f"(boost={high_overflow_boost}× for overflow≥{high_overflow_threshold})")
        print(f"  High-overflow (hard): {high_n} snaps × {high_overflow_boost}× "
              f"→ {high_eff_frac*100:.0f}% of draws")
        print(f"  Low-overflow  (easy): {low_n} snaps × 1×  "
              f"→ {(1-high_eff_frac)*100:.0f}% of draws")
        train_loader = DataLoader(
            train_ds,
            batch_size  = batch_size,
            sampler     = sampler,
            num_workers = num_workers,
            pin_memory  = pin,
            drop_last   = True,
            persistent_workers = (num_workers > 0),
        )
    else:
        print("\nOverflow weighting OFF")
        train_loader = DataLoader(
            train_ds,
            batch_size  = batch_size,
            shuffle     = True,
            num_workers = num_workers,
            pin_memory  = pin,
            drop_last   = True,
            persistent_workers = (num_workers > 0),
        )

    val_loader = DataLoader(
        val_ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = pin,
        drop_last   = False,
        persistent_workers = (num_workers > 0),
    )

    return {grid_size: train_loader}, {grid_size: val_loader}


# ── quick Colab inspection cell ───────────────────────────────────────────────

def inspect_manifest(manifest_path: str, drive_root: str, n_samples: int = 3):
    """
    Load the manifest and print a summary + test-load a few snapshots.
    Run this first in Colab to confirm everything works before training.

    Example:
        from dataset_from_manifest import inspect_manifest
        inspect_manifest(
            "/content/drive/MyDrive/preprocessed2/manifest.csv",
            "/content/drive/MyDrive",
        )
    """
    df = pd.read_csv(manifest_path)
    print("=== Manifest ===")
    print(f"  Total rows   : {len(df)}")
    print(f"  Status counts: {df['status'].value_counts().to_dict()}")
    print(f"  Grid sizes   : {sorted(df['grid_size'].unique())}")
    print(f"  Designs      : {sorted(df['design'].unique())}")
    print(f"  Iterations   : {sorted(df['iter'].unique())}")
    print(f"  Overflow     : {df['overflow'].min():.3f} – {df['overflow'].max():.3f}")
    print()

    ok = df[df["status"] == "ok"].head(n_samples)
    print(f"=== Test loading {n_samples} snapshots ===")
    for _, row in ok.iterrows():
        path = Path(drive_root) / row["path"]
        try:
            npz = np.load(str(path))
            keys = [k for k in npz.keys() if k != "meta"]
            shapes = {k: npz[k].shape for k in keys}
            print(f"  {row['snap_name']}")
            print(f"    path   : {path}")
            print(f"    shapes : {shapes}")
            print(f"    rho    : min={npz['rho'].min():.4f}  max={npz['rho'].max():.4f}  "
                  f"mean={npz['rho'].mean():.6f}")
            print(f"    phi    : min={npz['phi'].min():.2f}  max={npz['phi'].max():.2f}")
            print(f"    phi_lr : min={npz['phi_lr'].min():.2f}  max={npz['phi_lr'].max():.2f}")
            print(f"    overflow: {row['overflow']:.4f}")
        except Exception as e:
            print(f"  {row['snap_name']} — FAILED: {e}")
        print()
