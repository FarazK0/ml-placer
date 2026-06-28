# Integrating the ML Solver into OpenROAD

## Base commit

All modifications are relative to OpenROAD commit `db86188661` (tag: v2.0-26125).

```bash
git clone --recursive https://github.com/The-OpenROAD-Project/OpenROAD.git
cd OpenROAD
git checkout db86188661
git submodule update --init --recursive
```

## Files changed

Three files are new; ten are modifications of existing GPL source files.

```
src/gpl/CMakeLists.txt               modified  (mlSolver.cpp added to build target)
src/gpl/include/gpl/Replace.h        modified  (public API: setBinGridCntX2, setUseMlSolver, setMlModelPath, setMlLrDivisor)
src/gpl/src/densitySolver.h          NEW       (abstract DensitySolver interface)
src/gpl/src/fftSolver.h              modified  (refactored to implement DensitySolver interface)
src/gpl/src/mlSolver.h               NEW       (MLSolver declaration)
src/gpl/src/mlSolver.cpp             NEW       (MLSolver: subprocess spawn, binary IPC pipe protocol)
src/gpl/src/nesterovBase.h           modified  (solver_ pointer, useMlSolver flag, getDensityFFT accessor)
src/gpl/src/nesterovBase.cpp         modified  (solver dispatch, CSV dump logic, getDensityFFT)
src/gpl/src/nesterovPlace.h          modified  (nb2_ secondary grid, setSecondGrid)
src/gpl/src/nesterovPlace.cpp        modified  (nb2_ secondary grid, dump_cell_positions, iteration dump loop)
src/gpl/src/replace.cpp              modified  (binGridCntX2, setSecondGrid, useMlSolver wiring)
src/gpl/src/replace.i                modified  (SWIG bindings: bin_grid_count_2, use_ml_solver, ml_model_path, ml_lr_divisor)
src/gpl/src/replace.tcl              modified  (Tcl command arguments)
```

## Applying the patch

Copy the files from this repository into the cloned OpenROAD tree:

```bash
OPENROAD=/path/to/OpenROAD
PATCH=$(dirname "$0")   # root of this repo

cp $PATCH/openroad-patch/src/gpl/CMakeLists.txt            $OPENROAD/src/gpl/
cp $PATCH/openroad-patch/src/gpl/include/gpl/Replace.h     $OPENROAD/src/gpl/include/gpl/
cp $PATCH/openroad-patch/src/gpl/src/densitySolver.h       $OPENROAD/src/gpl/src/
cp $PATCH/openroad-patch/src/gpl/src/fftSolver.h           $OPENROAD/src/gpl/src/
cp $PATCH/openroad-patch/src/gpl/src/mlSolver.h            $OPENROAD/src/gpl/src/
cp $PATCH/openroad-patch/src/gpl/src/mlSolver.cpp          $OPENROAD/src/gpl/src/
cp $PATCH/openroad-patch/src/gpl/src/nesterovBase.h        $OPENROAD/src/gpl/src/
cp $PATCH/openroad-patch/src/gpl/src/nesterovBase.cpp      $OPENROAD/src/gpl/src/
cp $PATCH/openroad-patch/src/gpl/src/nesterovPlace.h       $OPENROAD/src/gpl/src/
cp $PATCH/openroad-patch/src/gpl/src/nesterovPlace.cpp     $OPENROAD/src/gpl/src/
cp $PATCH/openroad-patch/src/gpl/src/replace.cpp           $OPENROAD/src/gpl/src/
cp $PATCH/openroad-patch/src/gpl/src/replace.i             $OPENROAD/src/gpl/src/
cp $PATCH/openroad-patch/src/gpl/src/replace.tcl           $OPENROAD/src/gpl/src/
```

## Building

The Docker image used for development is included as `Dockerfile` in the repo root. It handles the Boost CMake workaround and runs `cmake` with the correct flags. To use it:

```bash
docker build -t openroad-ml .
docker run -it --gpus all openroad-ml bash
cd /OpenROAD-dev/OpenROAD/build && make -j$(nproc)
```

To build without Docker on Ubuntu 22.04, follow the standard OpenROAD build instructions, then run:

```bash
mkdir build && cd build
cmake .. \
  -DGUI_SUPPORT=ON \
  -DCMAKE_PREFIX_PATH="/usr/local;/opt/or-tools" \
  -DBoost_NO_BOOST_CMAKE=ON \
  -DBUILD_TESTING=OFF
make -j$(nproc)
```

PyTorch must be installed in the Python environment that OpenROAD's subprocess will use:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Python inference dependencies

The ML solver spawns `ml_infer.py` as a persistent subprocess. Dependencies:

```bash
pip install torch numpy
```

The inference script is located at `model/ml_infer.py` in this repository. It must be placed alongside the model checkpoint, or reachable via the path that `MLSolver` derives from the checkpoint path (it resolves `ml_infer.py` from `parent_path(modelPath_)`).

## Running with the ML solver

```tcl
read_lef  design.lef
read_def  design.def
initialize_floorplan -utilization 0.6 -site CoreSite -core_space 10
global_placement \
  -density 0.7 \
  -bin_grid_count 512 \
  -use_ml_solver \
  -ml_model_path /absolute/path/to/checkpoint.pt \
  -ml_lr_divisor 2
write_def placed.def
```

`ml_lr_divisor` must equal `bin_grid_count / 256` to keep the coarse LR grid fixed at 256:

| `bin_grid_count` | `ml_lr_divisor` |
|-----------------|----------------|
| 256             | 1              |
| 512             | 2              |
| 1024            | 4              |
| 2048            | 8              |
| 4096            | 16             |
