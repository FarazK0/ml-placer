# Hybrid Electrostatic Placement

**MEng Dissertation — Trinity College Dublin, 2026**

Replacing the FFT-based Poisson solver in OpenROAD's RePlAce global placer with a patch-based residual U-Net. The ML solver predicts a scalar potential residual over the electrostatic density field; forces are recovered via finite differences in C++.

---

## Results summary

| Grid size | FFT wall (s) | ML wall (s) | Slowdown |
|-----------|-------------|-------------|----------|
| 256²      | 167.3       | 276.8       | 1.65×    |
| 512²      | 178.4       | 337.6       | 1.89×    |
| 1024²     | 338.5       | 674.7       | 1.99×    |
| 2048²     | 720.5       | 1,576.0     | 2.19×    |
| 4096²     | 1,816.9     | 4,159.9     | 2.29×    |

*(ISPD18 test5, wall-clock scaling sweep, means over 3–4 runs.)*

The placement is slower end to end at every grid size tested for this implementation, and the gap
widens with grid size. This is driven almost entirely by the current
prototype's implementation, not the model itself: the C++ placer blocks on a
pipe read while a separate Python process runs inference, and this IPC wait
accounts for 90–96% of the ML solver's per-iteration cost. The GPU forward
pass alone is a small fraction of that (~106 ms of ~1,369 ms at 512²).

The underlying "pure" solver cost (ML inference divided by the estimated FFT
solve cost, with shared framework overhead subtracted from both) tells a more
favourable story and narrows toward parity as grid size grows, though
non-monotonically: 2.99× → 3.71× → 2.24× → 2.40× → 1.14× (256² to 4096²).
Eliminating the IPC boundary via in-process inference (LibTorch or ONNX
Runtime) is projected to bring the model to parity with FFT at 2048² and
below; model compression to 6–8M parameters would widen that margin further.
See `docs/crossover-analysis.md` for the full projection.

Placement quality (HPWL) is mixed: on the six training-distribution ISPD 2018
designs, ML achieves lower HPWL on four of six; on the three ISPD 2018
holdout designs, FFT is lower on all three. All eleven benchmarks evaluated
(nine ISPD 2018 designs plus two ISPD 2019 designs, including a 360,000
instance design not seen during training) converge to target density
overflow with the ML solver as the sole Poisson backend.

---

## Repository layout

```
├── Dockerfile                   # Build environment (OpenROAD + PyTorch, Ubuntu 22.04)
│
├── openroad-patch/              # All modifications to OpenROAD's GPL module
│   ├── INTEGRATION.md           # How to apply the patch and build
│   └── src/gpl/
│       ├── CMakeLists.txt
│       ├── include/gpl/
│       │   └── Replace.h
│       └── src/
│           ├── densitySolver.h  # Abstract solver interface (new)
│           ├── fftSolver.h      # Refactored to implement DensitySolver
│           ├── mlSolver.h       # MLSolver declaration (new)
│           ├── mlSolver.cpp     # IPC framework: subprocess spawn, binary pipe protocol (new)
│           ├── nesterovBase.h/cpp
│           ├── nesterovPlace.h/cpp
│           ├── replace.cpp
│           ├── replace.i        # SWIG bindings
│           └── replace.tcl      # Tcl API
│
├── model/                       # ML model
│   ├── model.py                 # PotentialRefinementCNN (12.5M param residual U-Net)
│   ├── ml_infer.py              # Inference subprocess: reads binary pipe, runs model, writes result
│   ├── losses.py                # Poisson penalty, force loss, curriculum weighting
│   ├── train.py                 # Training loop
│   ├── dataset.py               # .npz loader, patch sampling
│   └── export_model.py          # Checkpoint → TorchScript conversion
│
├── eval/                        # Evaluation tooling
│   ├── evaluate.tcl             # Parameterised per-run OpenROAD recipe
│   ├── run_eval.sh              # Batch driver: grid sweep, ml/fft modes
│   └── parse_results.py         # Log → CSV extraction
│
├── checkpoints/
│   └── README.md                # Google Drive link to trained checkpoint
│
└── docs/
    ├── architecture.md          # Model design decisions and reformulation history
    ├── data-inventory.md        # Pipeline artefact reference
    └── crossover-analysis.md    # IPC elimination crossover projection
```

---

## Setup

### Prerequisites

- Docker (recommended) or Ubuntu 22.04 with OpenROAD build dependencies
- NVIDIA GPU with CUDA 12.4+
- Python 3.10+

### Build

```bash
# 1. Build the Docker image
docker build -t openroad-ml .

# 2. Run with GPU access
docker run -it --gpus all openroad-ml bash

# 3. Inside the container, build OpenROAD
cd /OpenROAD-dev/OpenROAD/build && make -j$(nproc)
```

See [openroad-patch/INTEGRATION.md](openroad-patch/INTEGRATION.md) for full patch application and build instructions.

### Python dependencies

```bash
pip install torch numpy
# For GPU inference (recommended):
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### Checkpoint

The trained checkpoint (~50 MB) is too large for git. Download it from Google Drive and place it at a path of your choosing:

See [checkpoints/README.md](checkpoints/README.md) for the link.

---

## Usage

### Running evaluation (FFT vs ML sweep)

```bash
cd eval
# Edit run_eval.sh to set BENCHMARK_DIR and MODEL_PATH, then:
bash run_eval.sh
```

### Training from scratch

```bash
cd model
python train.py \
  --data_dir /path/to/snapshots \
  --manifest /path/to/manifest.csv \
  --output_dir checkpoints/
```

### Converting a checkpoint to TorchScript

```bash
cd model
python export_model.py \
  --checkpoint /path/to/checkpoint.pt \
  --output density_solver.pt \
  --bin_cnt_x 512 \
  --bin_cnt_y 512
```

---

## Base OpenROAD version

All modifications target OpenROAD commit `db86188661` (v2.0-26125).

---

## Citation

If you use this work, please cite:

```
Faraz Khan, "Hybrid Electrostatic Solving: Accelerating Global VLSI Placement
via Neural Refinement," MEng Dissertation, Trinity College Dublin, 2026.
```
