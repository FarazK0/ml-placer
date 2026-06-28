"""
train.py — Training loop for PotentialRefinementCNN.

Combines the base training loop from train_density_solver_v2.py with
the synthetic augmentation and design-holdout data pipeline from
train_density_solver_v2_synth_holdout_cfg.py.

Usage
-----
python train.py \\
  --manifest /path/to/manifest.csv \\
  --drive-root /content/drive/MyDrive \\
  --holdout-designs ispd18_test7 ispd18_test8 ispd18_test9 \\
  --checkpoint-path /path/to/checkpoint.pt \\
  --epochs 150 \\
  --synthetic-epoch-samples 600

Manifest columns:
  snap_name, run, design, utilisation, grid_size, iter, overflow, path, status

Training designs: ispd18_test1–6 (two utilisation levels each)
Holdout designs:  ispd18_test7, ispd18_test8, ispd18_test9
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm import tqdm

from model import (
    PotentialRefinementCNN,
    build_density_channels,
    gaussian_blur_torch,
    compute_conservative_forces,
)
from losses import density_weighted_loss, relative_l2_accuracy, force_cosine_similarity
from batched_inference import best_device, configure_cpu_threads


# ============================================================
# FFT utilities (for synthetic sample generation)
# ============================================================

def fft_poisson_solve(rho: np.ndarray) -> np.ndarray:
    """Solve ∇²φ = -ρ with periodic BCs via FFT. DC mode set to zero."""
    rho = rho.astype(np.float32, copy=False)
    H, W = rho.shape
    rho_k = np.fft.fft2(rho)
    kx = np.fft.fftfreq(H) * 2.0 * np.pi
    ky = np.fft.fftfreq(W) * 2.0 * np.pi
    kx, ky = np.meshgrid(kx, ky, indexing="ij")
    k2 = kx ** 2 + ky ** 2
    k2[0, 0] = 1.0
    phi_k = -rho_k / k2
    phi_k[0, 0] = 0.0
    return np.fft.ifft2(phi_k).real.astype(np.float32)


def downsample_avg(field: np.ndarray, target_size: int) -> np.ndarray:
    H, W = field.shape
    if target_size == H:
        return field.astype(np.float32, copy=False)
    factor = H // target_size
    t = torch.from_numpy(field)[None, None].float()
    return F.avg_pool2d(t, kernel_size=factor, stride=factor)[0, 0].numpy().astype(np.float32)


def upsample_bilinear(field: np.ndarray, target_size: int) -> np.ndarray:
    H, W = field.shape
    if H == target_size and W == target_size:
        return field.astype(np.float32, copy=False)
    t = torch.from_numpy(field)[None, None].float()
    return F.interpolate(t, size=(target_size, target_size),
                         mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float32)


# ============================================================
# Synthetic density generator
# ============================================================

def _gaussian2d(X, Y, cx, cy, sx, sy, amp):
    return amp * np.exp(-(((X - cx) ** 2) / (2 * sx * sx) + ((Y - cy) ** 2) / (2 * sy * sy)))


def make_placement_like_density(H: int, seed: int = 0) -> np.ndarray:
    """
    Generate synthetic density maps with structure loosely resembling
    placement snapshots: global imbalance, clusters, channels, hotspots,
    row-scale texture, macro holes, and correlated noise.
    """
    rng = np.random.default_rng(seed)
    xs = np.arange(H, dtype=np.float32)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    rho = np.zeros((H, H), dtype=np.float32)

    for _ in range(rng.integers(2, 5)):
        cx, cy = rng.uniform(0, H, size=2)
        s = rng.uniform(H / 7.0, H / 2.8)
        rho += _gaussian2d(X, Y, cx, cy, s, s, rng.uniform(0.5, 1.6))

    for _ in range(rng.integers(10, 22)):
        cx, cy = rng.uniform(0, H, size=2)
        sx = rng.uniform(H / 60.0, H / 14.0)
        sy = rng.uniform(H / 60.0, H / 14.0)
        rho += _gaussian2d(X, Y, cx, cy, sx, sy, rng.uniform(0.5, 2.0))

    for _ in range(rng.integers(3, 8)):
        cx, cy = rng.uniform(0, H, size=2)
        short = rng.uniform(H / 90.0, H / 30.0)
        long  = rng.uniform(H / 8.0, H / 3.0)
        sx, sy = (long, short) if rng.random() < 0.5 else (short, long)
        rho += _gaussian2d(X, Y, cx, cy, sx, sy, rng.uniform(0.3, 1.2))

    for _ in range(rng.integers(8, 20)):
        cx, cy = rng.uniform(0, H, size=2)
        s = rng.uniform(H / 150.0, H / 60.0)
        rho += _gaussian2d(X, Y, cx, cy, s, s, rng.uniform(1.2, 3.5))

    row_period = float(rng.uniform(max(8.0, H / 64.0), max(16.0, H / 24.0)))
    col_period = float(rng.uniform(max(8.0, H / 64.0), max(16.0, H / 24.0)))
    rho += 0.05 * (1.0 + np.sin(2.0 * np.pi * X / row_period)).astype(np.float32)
    rho += 0.05 * (1.0 + np.cos(2.0 * np.pi * Y / col_period)).astype(np.float32)

    blockage_mask = np.ones((H, H), dtype=np.float32)
    for _ in range(rng.integers(1, 4)):
        w = int(rng.integers(max(8, H // 18), max(16, H // 7)))
        h = int(rng.integers(max(8, H // 18), max(16, H // 7)))
        x0 = int(rng.integers(0, max(1, H - w)))
        y0 = int(rng.integers(0, max(1, H - h)))
        blockage_mask[x0:x0 + w, y0:y0 + h] *= rng.uniform(0.0, 0.25)
    rho *= blockage_mask

    noise = torch.from_numpy(rng.standard_normal((H, H)).astype(np.float32))[None, None]
    noise = gaussian_blur_torch(noise, sigma=max(1.5, H / 128.0))[0, 0].numpy()
    rho  += 0.12 * noise.astype(np.float32)
    rho   = np.clip(rho, 0.0, None)
    q = float(np.percentile(rho, 30))
    rho[rho < q] *= 0.15

    mean_target = float(rng.uniform(0.35, 0.85))
    rho = rho * (mean_target / (float(rho.mean()) + 1e-8))
    return rho.astype(np.float32)


# ============================================================
# Dataset patch builder
# ============================================================

class _PatchBuilderMixin:
    def _coord_grid(self, i, j, ph, n_hr):
        xs = 2.0 * ((np.arange(i, i + ph) + 0.5) / n_hr) - 1.0
        ys = 2.0 * ((np.arange(j, j + ph) + 0.5) / n_hr) - 1.0
        xg, yg = np.meshgrid(xs, ys, indexing="ij")
        return xg.astype(np.float32), yg.astype(np.float32)

    def _safe_patch(self, field, i, j, ph):
        H, W  = field.shape
        patch = field[i:min(i + ph, H), j:min(j + ph, W)]
        dh, dw = ph - patch.shape[0], ph - patch.shape[1]
        if dh > 0 or dw > 0:
            patch = np.pad(patch, ((0, dh), (0, dw)), mode="edge")
        return patch

    def _build_sample(self, phi_hr, rho_hr, phi_lr, patch_size, train,
                      overflow=None, force_x=None, force_y=None):
        n_hr = rho_hr.shape[0]
        phi_lr_mean = float(phi_lr.mean())
        phi_lr_std  = float(phi_lr.std()) + 1e-6

        phi_lr_up = upsample_bilinear(phi_lr, n_hr)
        rho_chans = build_density_channels(rho_hr)

        ph = patch_size
        if n_hr > ph:
            if train:
                i = np.random.randint(0, n_hr - ph + 1)
                j = np.random.randint(0, n_hr - ph + 1)
            else:
                i = j = (n_hr - ph) // 2
        else:
            i = j = 0

        phi_lr_patch  = self._safe_patch(phi_lr_up, i, j, ph)
        phi_hr_patch  = self._safe_patch(phi_hr,    i, j, ph)
        rho_ch_patches = np.stack(
            [self._safe_patch(rho_chans[c], i, j, ph) for c in range(5)], axis=0
        )
        spike_mask_patch = rho_ch_patches[4:5]

        phi_lr_norm = (phi_lr_patch - phi_lr_mean) / phi_lr_std
        phi_hr_norm = (phi_hr_patch - phi_lr_mean) / phi_lr_std

        phi_res_patch = phi_hr_norm - phi_lr_norm
        phi_tgt_scale = float(phi_res_patch.std()) + 1e-6

        xg, yg = self._coord_grid(i, j, ph, n_hr)
        x = np.concatenate(
            [phi_lr_norm[None], rho_ch_patches, xg[None], yg[None]], axis=0
        ).astype(np.float32)

        bn_size = ph // 8
        pool_k  = phi_lr.shape[0] // bn_size
        phi_lr_16 = F.avg_pool2d(
            torch.from_numpy(phi_lr)[None, None].float(),
            kernel_size=pool_k, stride=pool_k,
        )
        phi_lr_16 = ((phi_lr_16 - phi_lr_mean) / (phi_lr_std + 1e-6)).squeeze(0)

        out = {
            "input":         torch.from_numpy(x),
            "phi_hr":        torch.from_numpy(phi_hr_norm[None]).float(),
            "phi_lr":        torch.from_numpy(phi_lr_norm[None]).float(),
            "spike_mask":    torch.from_numpy(spike_mask_patch).float(),
            "phi_lr_16":     phi_lr_16.float(),
            "phi_tgt_scale": torch.tensor(phi_tgt_scale, dtype=torch.float32),
            "overflow":      torch.tensor(float(0.0 if overflow is None else overflow), dtype=torch.float32),
        }
        if force_x is not None and force_y is not None:
            out["force_x"] = torch.from_numpy(self._safe_patch(force_x, i, j, ph)[None] / phi_lr_std).float()
            out["force_y"] = torch.from_numpy(self._safe_patch(force_y, i, j, ph)[None] / phi_lr_std).float()
        return out


class RealManifestDataset(Dataset, _PatchBuilderMixin):
    def __init__(self, rows, drive_root, patch_size=128, lr_size=256, train=True):
        self.rows       = rows.reset_index(drop=True)
        self.drive_root = drive_root
        self.patch_size = patch_size
        self.lr_size    = lr_size
        self.train      = train

    def __len__(self):
        return len(self.rows)

    def _resolve_path(self, rel_path):
        p = Path(rel_path)
        return str(p) if p.is_absolute() else str(Path(self.drive_root) / rel_path)

    def __getitem__(self, idx):
        row  = self.rows.iloc[idx]
        path = self._resolve_path(str(row["path"]))
        data = np.load(path, allow_pickle=True)

        force_x = force_y = None
        if isinstance(data, np.lib.npyio.NpzFile):
            keys = set(data.files)
            if {"phi_hr", "rho_hr"} <= keys:
                phi_hr, rho_hr = data["phi_hr"].astype(np.float32), data["rho_hr"].astype(np.float32)
            elif {"phi", "rho"} <= keys:
                phi_hr, rho_hr = data["phi"].astype(np.float32), data["rho"].astype(np.float32)
            else:
                raise KeyError(f"{path} missing phi/rho keys; found {sorted(keys)}")
            phi_lr = data["phi_lr"].astype(np.float32) if "phi_lr" in keys \
                     else fft_poisson_solve(downsample_avg(rho_hr, self.lr_size))
            if "force_x" in keys and "force_y" in keys:
                force_x = data["force_x"].astype(np.float32)
                force_y = data["force_y"].astype(np.float32)
        else:
            loaded = np.load(path, allow_pickle=True)
            phi_hr, rho_hr = (loaded[0].astype(np.float32), loaded[1].astype(np.float32))
            phi_lr = fft_poisson_solve(downsample_avg(rho_hr, self.lr_size))

        overflow = float(row["overflow"]) if "overflow" in row and not pd.isna(row["overflow"]) else None
        return self._build_sample(phi_hr, rho_hr, phi_lr,
                                  self.patch_size, self.train,
                                  overflow, force_x, force_y)


class SyntheticPlacementDataset(Dataset, _PatchBuilderMixin):
    def __init__(self, synthetic_epoch_samples, grid_size=512, lr_size=256, patch_size=128, seed=0):
        self.synthetic_epoch_samples = int(synthetic_epoch_samples)
        self.grid_size = int(grid_size)
        self.lr_size   = int(lr_size)
        self.patch_size = int(patch_size)
        self.seed      = int(seed)

    def __len__(self):
        return self.synthetic_epoch_samples

    def __getitem__(self, idx):
        rho_hr = make_placement_like_density(self.grid_size, self.seed + idx * 9973)
        phi_hr = fft_poisson_solve(rho_hr)
        phi_lr = fft_poisson_solve(downsample_avg(rho_hr, self.lr_size))
        force_y, force_x = np.gradient(-phi_hr.astype(np.float32))
        return self._build_sample(phi_hr, rho_hr, phi_lr, self.patch_size, True,
                                  overflow=0.0,
                                  force_x=force_x.astype(np.float32),
                                  force_y=force_y.astype(np.float32))


# ============================================================
# Data loader factory
# ============================================================

def build_loaders(
    manifest_path: str,
    drive_root: str,
    holdout_designs: Sequence[str],
    grid_size: int = 512,
    lr_size: int = 256,
    patch_size: int = 128,
    batch_size: int = 16,
    num_workers: int = 4,
    synthetic_epoch_samples: int = 0,
    synthetic_weight: float = 1.0,
    seed: int = 0,
) -> Tuple[Dict, Dict]:
    manifest = pd.read_csv(manifest_path)
    manifest = manifest[manifest["grid_size"] == grid_size].copy()
    if "status" in manifest.columns:
        manifest = manifest[manifest["status"] == "ok"].copy()

    holdout_designs = list(holdout_designs)
    train_rows = manifest[~manifest["design"].isin(holdout_designs)].copy()
    val_rows   = manifest[ manifest["design"].isin(holdout_designs)].copy()

    if train_rows.empty:
        raise ValueError("Training split is empty after holdout filtering.")
    if val_rows.empty:
        raise ValueError("Validation split is empty after holdout filtering.")

    train_real = RealManifestDataset(train_rows, drive_root, patch_size, lr_size, train=True)
    val_real   = RealManifestDataset(val_rows,   drive_root, patch_size, lr_size, train=False)

    synth_count = int(round(synthetic_epoch_samples * synthetic_weight))
    if synth_count > 0:
        synth_ds = SyntheticPlacementDataset(synth_count, grid_size, lr_size, patch_size, seed)
        train_ds = ConcatDataset([train_real, synth_ds])
    else:
        train_ds = train_real

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin,
                              drop_last=True, persistent_workers=(num_workers > 0))
    val_loader   = DataLoader(val_real, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin,
                              drop_last=False, persistent_workers=(num_workers > 0))
    return {grid_size: train_loader}, {grid_size: val_loader}


# ============================================================
# Validation
# ============================================================

@torch.no_grad()
def validate_epoch(model, val_loaders, device):
    model.eval()
    totals = defaultdict(float)
    n = 0
    w_fixed = {"potential": 1.0, "gradient": 0.5, "force_direction": 0.05,
               "poisson": 1.0, "smoothness": 0.1}

    for n_hr, loader in val_loaders.items():
        for batch in tqdm(loader, desc=f"Val {n_hr}", leave=False, ncols=110):
            x          = batch["input"].to(device)
            phi_hr_gt  = batch["phi_hr"].to(device)
            spike_mask = batch["spike_mask"].to(device)
            phi_lr_16  = batch["phi_lr_16"].to(device)
            tgt_scale  = batch.get("phi_tgt_scale", None)
            if tgt_scale is not None:
                tgt_scale = tgt_scale.to(device)

            with torch.inference_mode():
                phi_res  = model(x, phi_lr_16=phi_lr_16)
            phi_pred = x[:, 0:1] + phi_res

            loss, loss_terms = density_weighted_loss(
                phi_res, x[:, 0:1], phi_hr_gt, x[:, 1:2], spike_mask,
                weights=w_fixed, tgt_scale=tgt_scale, poisson_calibrate=True,
            )
            totals["val_loss"]  += loss.item()
            totals["acc_pot"]   += relative_l2_accuracy(phi_pred, phi_hr_gt, remove_mean=True)
            totals["acc_res"]   += relative_l2_accuracy(phi_res, phi_hr_gt - x[:, 0:1])
            totals["force_cos"] += force_cosine_similarity(phi_pred, phi_hr_gt)
            for k, v in loss_terms.items():
                totals[f"loss_{k}"] += v

            sm  = spike_mask
            bg  = 1.0 - sm
            err = (phi_pred - phi_hr_gt).abs()
            totals["mae_spike"]  += (err * sm).sum().item() / sm.sum().clamp(min=1).item()
            totals["mae_bg"]     += (err * bg).sum().item() / bg.sum().clamp(min=1).item()
            totals["res_std"]    += phi_res.std().item()
            totals["res_absmax"] += phi_res.abs().max().item()
            n += 1

    return {k: v / n for k, v in totals.items()}


# ============================================================
# Training loop
# ============================================================

def train_epoch(model, loaders, optimizer, device, epoch, epochs, accum_steps=4):
    model.train()
    total_loss = 0.0
    terms_acc  = defaultdict(float)
    n = 0

    weights = {
        "potential":       1.0,
        "gradient":        min(1.0, epoch / 30),
        "force_direction": 0.05,
        "poisson":         min(2.0, epoch / 15),
        "smoothness":      0.001,
    }

    for n_hr, loader in loaders.items():
        pbar = tqdm(loader, desc=f"Train {n_hr}", leave=False, ncols=120)
        optimizer.zero_grad(set_to_none=True)

        for i, batch in enumerate(pbar):
            x          = batch["input"].to(device)
            phi_hr_gt  = batch["phi_hr"].to(device)
            spike_mask = batch["spike_mask"].to(device)
            phi_lr_16  = batch["phi_lr_16"].to(device)
            tgt_scale  = batch.get("phi_tgt_scale", None)
            if tgt_scale is not None:
                tgt_scale = tgt_scale.to(device)

            gt_forces = None
            if "force_x" in batch and "force_y" in batch:
                gt_forces = torch.cat([batch["force_x"].to(device),
                                       batch["force_y"].to(device)], dim=1)

            if "overflow" in batch:
                ov = batch["overflow"].to(device)
                overflow_scale = (1.0 - ov).clamp(min=0.0).pow(1.5).clamp(min=0.02).mean()
            else:
                overflow_scale = torch.tensor(1.0, device=device)

            phi_res = model(x, phi_lr_16=phi_lr_16)
            loss, terms = density_weighted_loss(
                phi_res, x[:, 0:1], phi_hr_gt, x[:, 1:2], spike_mask,
                weights=weights, gt_forces=gt_forces, tgt_scale=tgt_scale,
            )
            loss = loss * overflow_scale
            (loss / accum_steps).backward()

            if (i + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item()
            for k, v in terms.items():
                terms_acc[k] += v
            n += 1
            pbar.set_postfix({"loss": f"{loss.item():.3e}",
                              "pot":  f"{terms['potential_mse']:.3e}"})

    return total_loss / n, {k: v / n for k, v in terms_acc.items()}


def train_model(
    model, loaders, optimizer, scheduler=None,
    epochs=150, device="cuda", start_epoch=1,
    checkpoint_path="checkpoint.pt", accum_steps=4,
    val_loaders=None, log_dir=None, drive_log_dir=None,
):
    model.to(device)
    _val_loaders = val_loaders if val_loaders is not None else loaders

    log_dir = Path(log_dir or Path(checkpoint_path).parent / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    if drive_log_dir is not None:
        drive_log_dir = Path(drive_log_dir)
        drive_log_dir.mkdir(parents=True, exist_ok=True)

    csv_path = log_dir / "training_log.csv"
    CSV_FIELDS = [
        "epoch", "timestamp", "train_loss",
        "loss_potential_mse", "loss_gradient_mse", "loss_poisson",
        "loss_smoothness", "loss_total",
        "val_loss", "acc_pot", "acc_res", "force_cos",
        "mae_spike", "mae_bg", "spike_bg_ratio",
        "res_std", "res_absmax", "lr", "epoch_secs",
    ]
    write_header = not csv_path.exists() or start_epoch == 1
    csv_fh = open(csv_path, "a", newline="")
    csv_w  = csv.DictWriter(csv_fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
    if write_header:
        csv_w.writeheader(); csv_fh.flush()

    history = defaultdict(list)

    def _sync_to_drive(files):
        if drive_log_dir is None:
            return
        for f in files:
            try:
                shutil.copy2(f, drive_log_dir / f.name)
            except Exception as e:
                print(f"  [drive] copy failed: {f.name} — {e}")

    print(f"Training | device={device} | logs → {log_dir}")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        print(f"\nEpoch {epoch:03d}/{epochs}")

        train_loss, train_terms = train_epoch(
            model, loaders, optimizer, device, epoch, epochs, accum_steps
        )
        val_metrics = validate_epoch(model, _val_loaders, device)
        epoch_secs  = time.perf_counter() - t0
        lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            scheduler.step(val_metrics["val_loss"])

        print(f"  Train {train_loss:.3e}  |  Val {val_metrics['val_loss']:.3e}  |  {epoch_secs:.0f}s")
        print(f"  acc_pot={val_metrics['acc_pot']:.1f}%  acc_res={val_metrics['acc_res']:.1f}%  "
              f"force_cos={val_metrics['force_cos']:.4f}  LR={lr:.2e}")
        if val_metrics["force_cos"] > 0.95:
            print("  ★  force_cos > 0.95")

        row = {
            "epoch": epoch, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "train_loss": train_loss,
            "loss_potential_mse": train_terms.get("potential_mse", 0),
            "loss_gradient_mse":  train_terms.get("gradient_mse",  0),
            "loss_poisson":       train_terms.get("poisson",        0),
            "loss_smoothness":    train_terms.get("smoothness",     0),
            "loss_total":         train_terms.get("total",          0),
            **{k: val_metrics[k] for k in ["val_loss", "acc_pot", "acc_res", "force_cos",
                                            "mae_spike", "mae_bg", "res_std", "res_absmax"]},
            "spike_bg_ratio": val_metrics["mae_spike"] / max(val_metrics["mae_bg"], 1e-12),
            "lr": lr, "epoch_secs": epoch_secs,
        }
        csv_w.writerow(row); csv_fh.flush()

        for key in ["val_loss", "acc_pot", "acc_res", "force_cos", "res_std", "mae_spike", "mae_bg"]:
            history[key].append(val_metrics[key])
        history["train_loss"].append(train_loss)
        history["lr"].append(lr)
        history["epoch"].append(epoch)

        ckpt = {
            "epoch":       epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "history":     dict(history),
            "train_loss":  train_loss,
            "val_metrics": val_metrics,
            "train_terms": train_terms,
            "lr":          lr,
        }
        torch.save(ckpt, checkpoint_path)
        _sync_to_drive([csv_path, Path(checkpoint_path)])
        print(f"  Saved → {Path(checkpoint_path).name}")

    csv_fh.close()
    return dict(history)


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest",         required=True)
    p.add_argument("--drive-root",       required=True)
    p.add_argument("--checkpoint-path",  default="checkpoint.pt")
    p.add_argument("--holdout-designs",  nargs="+",
                   default=["ispd18_test7", "ispd18_test8", "ispd18_test9"])
    p.add_argument("--grid-size",        type=int,   default=512)
    p.add_argument("--lr-size",          type=int,   default=256)
    p.add_argument("--patch-size",       type=int,   default=128)
    p.add_argument("--batch-size",       type=int,   default=16)
    p.add_argument("--accum-steps",      type=int,   default=2)
    p.add_argument("--epochs",           type=int,   default=150)
    p.add_argument("--lr",               type=float, default=1e-3)
    p.add_argument("--weight-decay",     type=float, default=1e-5)
    p.add_argument("--base-ch",          type=int,   default=96)
    p.add_argument("--in-channels",      type=int,   default=8)
    p.add_argument("--synthetic-epoch-samples", type=int,   default=600)
    p.add_argument("--synthetic-weight", type=float, default=1.0)
    p.add_argument("--num-workers",      type=int,   default=2)
    p.add_argument("--log-dir",          default=None)
    p.add_argument("--drive-log-dir",    default=None)
    p.add_argument("--seed",             type=int,   default=0)
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = best_device()
    print(f"Device: {device}")
    if device.type == "cpu":
        configure_cpu_threads()

    train_loaders, val_loaders = build_loaders(
        manifest_path=args.manifest,
        drive_root=args.drive_root,
        holdout_designs=args.holdout_designs,
        grid_size=args.grid_size,
        lr_size=args.lr_size,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        synthetic_epoch_samples=args.synthetic_epoch_samples,
        synthetic_weight=args.synthetic_weight,
        seed=args.seed,
    )

    model = PotentialRefinementCNN(in_ch=args.in_channels, base_ch=args.base_ch)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.6, patience=3, min_lr=1e-6
    )

    start_epoch = 1
    if os.path.exists(args.checkpoint_path):
        print(f"Resuming from {args.checkpoint_path}")
        ckpt = torch.load(args.checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optim_state"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        start_epoch = int(ckpt["epoch"]) + 1

    train_model(
        model=model, loaders=train_loaders, val_loaders=val_loaders,
        optimizer=optimizer, scheduler=scheduler,
        epochs=args.epochs, device=device, start_epoch=start_epoch,
        checkpoint_path=args.checkpoint_path, accum_steps=args.accum_steps,
        log_dir=args.log_dir, drive_log_dir=args.drive_log_dir,
    )


if __name__ == "__main__":
    main()
