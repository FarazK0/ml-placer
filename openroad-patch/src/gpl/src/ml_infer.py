"""
ml_infer.py — Persistent inference server for MLSolver (self-contained v2 version).

Spawned once by MLSolver constructor, stays alive for the entire placement run.
Communicates via stdin/stdout pipes.

Protocol (binary, all little-endian):
  Startup:
    Python → C++:  [int32 = 0]          ready signal after model load

  Each iteration:
    C++    → Python: [int32 W][int32 H][2*H*W x float32]
               ch0 = phi_lr_up_norm
               ch1 = raw rho
    Python → C++:    [int32 M][M x float32]   M = H*W

Output:
    residual phi [H*W float32] — normalized residual, C++ denormalizes
"""

import math
import struct
import sys
import time
import numpy as np


def _read_exact(stream, n_bytes):
    """Read exactly n_bytes or return None on EOF."""
    buf = b""
    while len(buf) < n_bytes:
        chunk = stream.read(n_bytes - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf

def _append_timing_line(text: str):
    with open("/tmp/ml_infer_timing.log", "a") as f:
        f.write(text + "\n")
        f.flush()

def gaussian_blur_torch(x, sigma: float, F):
    min_dim = min(x.shape[2], x.shape[3])
    max_radius = max(1, min_dim // 2 - 1)
    radius = min(math.ceil(3 * sigma), max_radius)
    ks = 2 * radius + 1
    coords = x.new_tensor(np.arange(ks, dtype=np.float32) - radius)
    kernel_1d = (-0.5 * (coords / sigma) ** 2).exp()
    kernel_1d = kernel_1d / kernel_1d.sum()

    pad = radius
    k_h = kernel_1d.view(1, 1, 1, ks)
    out = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    out = F.conv2d(out, k_h)

    k_v = kernel_1d.view(1, 1, ks, 1)
    out = F.pad(out, (0, 0, pad, pad), mode="reflect")
    out = F.conv2d(out, k_v)
    return out


def build_density_channels(rho: np.ndarray, torch, F) -> np.ndarray:
    eps = 1e-9
    p95 = float(np.percentile(rho, 95)) + eps
    p90 = float(np.percentile(rho, 90))

    scale = 1.0 / p95
    rho_log = np.log1p(np.maximum(rho * scale, 0.0)).astype(np.float32)

    mu = rho_log.mean()
    sd = rho_log.std() + eps
    rho_log_norm = (rho_log - mu) / sd

    t = torch.from_numpy(rho_log_norm)[None, None]
    blur2  = gaussian_blur_torch(t, sigma=2.0,  F=F)[0, 0].numpy()
    blur8  = gaussian_blur_torch(t, sigma=8.0,  F=F)[0, 0].numpy()
    blur24 = gaussian_blur_torch(t, sigma=24.0, F=F)[0, 0].numpy()

    spike_mask = (rho > p90).astype(np.float32)

    return np.stack([rho_log_norm, blur2, blur8, blur24, spike_mask], axis=0).astype(np.float32)


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: ml_infer.py <model_path>\n")
        sys.exit(1)

    model_path = sys.argv[1]

    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        sys.stderr.write("[ml_infer] torch not installed. Run: pip3 install torch\n")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        model = torch.jit.load(model_path, map_location=device)
        model.eval()
        sys.stderr.write(f"[ml_infer] Model loaded: {model_path}  device={device}\n")
        sys.stderr.flush()
    except Exception as e:
        sys.stderr.write(f"[ml_infer] Failed to load model: {e}\n")
        sys.stderr.flush()
        sys.exit(1)

    stdin  = open(sys.stdin.fileno(),  "rb", buffering=0)
    stdout = open(sys.stdout.fileno(), "wb", buffering=0)

    stdout.write(struct.pack("i", 0))
    stdout.flush()

    while True:
        try:
            t0 = time.perf_counter()

            hdr = _read_exact(stdin, 8)
            if hdr is None:
                break

            W, H = struct.unpack("ii", hdr)
            n_in = 2 * H * W

            raw = _read_exact(stdin, n_in * 4)
            if raw is None:
                break
            t1 = time.perf_counter()

            arr = np.frombuffer(raw, dtype=np.float32).copy()
            phi = arr[0:H * W].reshape(H, W)
            rho = arr[H * W:].reshape(H, W)

            rho_ch = build_density_channels(rho, torch=torch, F=F)
            t2 = time.perf_counter()

            patch   = 128
            overlap = 16
            stride  = patch - overlap

            acc    = torch.zeros((H, W), device=device)
            weight = torch.zeros((H, W), device=device)

            bn     = 16
            pool_k = H // bn
            phi_t     = torch.from_numpy(phi).unsqueeze(0).unsqueeze(0).to(device)
            phi_lr_16 = F.avg_pool2d(phi_t, kernel_size=pool_k, stride=pool_k)
            t3 = time.perf_counter()

            hann_1d = torch.hann_window(patch, periodic=False, device=device)
            blend_w = hann_1d.unsqueeze(0) * hann_1d.unsqueeze(1)  # (patch, patch)

            ys_list = list(range(0, H - patch + 1, stride))
            xs_list = list(range(0, W - patch + 1, stride))
            if ys_list[-1] + patch < H:
                ys_list.append(H - patch)
            if xs_list[-1] + patch < W:
                xs_list.append(W - patch)

            # Build origin arrays for all N patches at once.
            origins = [(i, j) for i in ys_list for j in xs_list]
            N = len(origins)
            i_origins = np.array([o[0] for o in origins], dtype=np.int64)  # (N,)
            j_origins = np.array([o[1] for o in origins], dtype=np.int64)  # (N,)

            # Row/col index arrays: (N, patch)
            row_idx = i_origins[:, None] + np.arange(patch, dtype=np.int64)[None, :]
            col_idx = j_origins[:, None] + np.arange(patch, dtype=np.int64)[None, :]

            # Advanced indexing: rows vary along axis 1, cols along axis 2.
            # rows (N,patch,1) x cols (N,1,patch) -> (N,patch,patch)
            rows = row_idx[:, :, None]  # (N, patch, 1)
            cols = col_idx[:, None, :]  # (N, 1, patch)

            phi_batch = phi[rows, cols]                    # (N, patch, patch)
            rho_batch = rho_ch[:, rows, cols]             # (5, N, patch, patch)
            rho_batch = rho_batch.transpose(1, 0, 2, 3)  # (N, 5, patch, patch)

            # Normalised spatial coordinate grids, identical to the per-patch meshgrid.
            xs_c = 2.0 * ((row_idx + 0.5) / H) - 1.0    # (N, patch)
            ys_c = 2.0 * ((col_idx + 0.5) / W) - 1.0    # (N, patch)
            xg = xs_c[:, :, None] * np.ones((1, 1, patch), dtype=np.float32)  # (N,patch,patch)
            yg = ys_c[:, None, :] * np.ones((1, patch, 1), dtype=np.float32)  # (N,patch,patch)

            # Assemble full input batch: (N, 8, patch, patch)
            x_batch_np = np.concatenate([
                phi_batch[:, None],          # (N, 1, patch, patch)
                rho_batch,                   # (N, 5, patch, patch)
                xg[:, None].astype(np.float32),  # (N, 1, patch, patch)
                yg[:, None].astype(np.float32),  # (N, 1, patch, patch)
            ], axis=1).astype(np.float32)

            # Single forward pass over all patches in parallel on GPU.
            # phi_lr_16 is (1,1,16,16) — expand to (N,1,16,16) for the batch.
            x_batch   = torch.from_numpy(x_batch_np).to(device)
            phi_batch_lr = phi_lr_16.expand(N, -1, -1, -1)  # (N, 1, 16, 16)

            with torch.no_grad():
                out_batch = model(x_batch, phi_batch_lr)  # (N, 1, patch, patch)

            # Scatter results back into the accumulation grid.
            for k, (i, j) in enumerate(origins):
                acc[i:i + patch, j:j + patch]    += out_batch[k, 0] * blend_w
                weight[i:i + patch, j:j + patch] += blend_w

            if device == "cuda":
                torch.cuda.synchronize()
            t4 = time.perf_counter()

            result = (acc / weight.clamp(min=1e-6)).detach().cpu().numpy().astype(np.float32).ravel()
            t5 = time.perf_counter()

            M = len(result)
            stdout.write(struct.pack("i", M))
            stdout.write(result.tobytes())
            stdout.flush()
            t6 = time.perf_counter()

            _append_timing_line(
                "[ml_infer] "
                f"W={W} H={H} "
                f"read_ms={(t1 - t0) * 1000:.3f} "
                f"density_ms={(t2 - t1) * 1000:.3f} "
                f"phi16_ms={(t3 - t2) * 1000:.3f} "
                f"model_ms={(t4 - t3) * 1000:.3f} "
                f"stitch_ms={(t5 - t4) * 1000:.3f} "
                f"write_ms={(t6 - t5) * 1000:.3f} "
                f"total_ms={(t6 - t0) * 1000:.3f}"
            )

        except Exception:
            import traceback
            sys.stderr.write("[ml_infer] CRASH in main loop:\n")
            sys.stderr.write(traceback.format_exc())
            sys.stderr.flush()
            raise

    sys.stderr.write("[ml_infer] Exiting cleanly.\n")
    sys.stderr.flush()


if __name__ == "__main__":
    main()