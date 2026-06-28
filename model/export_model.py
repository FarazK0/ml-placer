"""
export_model.py — Convert a PotentialRefinementCNN checkpoint to TorchScript.

The trained checkpoint stores weights only (model_state dict). This script
loads the weights, instantiates the architecture, and exports a TorchScript
module that can be loaded by ml_infer.py without importing model.py.

Usage
-----
python export_model.py \\
  --checkpoint /path/to/checkpoint.pt \\
  --output     /path/to/density_solver.pt \\
  --bin-cnt    512

Then pass the output to OpenROAD:
  global_placement -use_ml_solver -ml_model_path /path/to/density_solver.pt

Notes
-----
torch.jit.trace bakes in the branch executed at trace time. The model's
forward() has a return_forces argument that defaults to False. Tracing with
the default call means the traced model always returns phi_res only (1 channel),
which is what ml_infer.py expects. Do not trace with return_forces=True.

The example input shape used for tracing is [1, 8, bin_cnt, bin_cnt].
phi_lr_16 is passed as None during tracing — the embed branch is still
compiled, but the None path is what C++ uses in practice.
"""

import argparse
import torch
from model import PotentialRefinementCNN


def export(
    checkpoint_path: str,
    output_path: str,
    bin_cnt: int = 512,
    in_ch: int = 8,
    base_ch: int = 96,
) -> None:
    model = PotentialRefinementCNN(in_ch=in_ch, base_ch=base_ch)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Architecture: in_ch={in_ch}, base_ch={base_ch}, params={n_params:,}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state" in ckpt:
        state = ckpt["model_state"]
        epoch = ckpt.get("epoch", "?")
        print(f"Loaded checkpoint from epoch {epoch}")
    else:
        # Bare state dict (older format)
        state = ckpt
    model.load_state_dict(state)
    model.eval()

    example = torch.zeros(1, in_ch, bin_cnt, bin_cnt)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)

    traced.save(output_path)
    print(f"TorchScript model saved to: {output_path}")

    # Quick sanity check
    loaded = torch.jit.load(output_path)
    out = loaded(example)
    assert out.shape == (1, 1, bin_cnt, bin_cnt), f"Unexpected output shape: {out.shape}"
    print(f"Sanity check passed: output shape {tuple(out.shape)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export checkpoint to TorchScript")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--output",     required=True, help="Output TorchScript .pt path")
    p.add_argument("--bin-cnt",    type=int, default=512,
                   help="Bin grid count (spatial size used for tracing, default 512)")
    p.add_argument("--base-ch",    type=int, default=96,
                   help="Base channel count (must match training config, default 96)")
    p.add_argument("--in-channels", type=int, default=8,
                   help="Input channels (default 8)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        bin_cnt=args.bin_cnt,
        in_ch=args.in_channels,
        base_ch=args.base_ch,
    )
