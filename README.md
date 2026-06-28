# Hybrid Electrostatic Placement

**MEng Dissertation — Trinity College Dublin, 2026**

Replacing the FFT-based Poisson solver in OpenROAD's RePlAce global placer with a patch-based residual U-Net. The ML solver predicts a scalar potential residual over the electrostatic density field; forces are recovered via finite differences in C++.

---

## Results summary

| Grid size | FFT solver (ms/iter) | ML solver (ms/iter) | Ratio |
|-----------|---------------------|---------------------|-------|
| 256²      | 2.1                 | 46.9                | 22.3× |
| 512²      | 5.6                 | 117.3               | 20.9× |
| 1024²     | 23.0                | 184.4               | 8.0×  |
| 2048²     | 92.4                | 431.6               | 4.7×  |
| 4096²     | 446.8               | 1928.7              | 4.3×  |

The ML solver does not reach FFT parity at any practical grid size. The bottleneck is GPU compute (99–100% SM utilisation on an RTX 6000 Ada), not IPC or memory transfer. Eliminating the Python subprocess IPC in favour of in-process C++ inference is the primary lever for a future crossover at large grid sizes.

Placement quality (HPWL) matches or improves on the FFT baseline in two of three holdout designs at 512² grid.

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
