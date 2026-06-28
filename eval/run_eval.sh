#!/usr/bin/env bash
# run_eval.sh - driver for evaluate.tcl (checklist groups 4 and 5)
#
# Runs one OpenROAD process per (design x grid x solver) so memory is freed
# between runs and a single OOM/crash cannot abort the sweep. Resumes via the
# DONE marker written by evaluate.tcl. Optionally wraps each run with an
# nvidia-smi sampler for the GPU-side group-5 data.
#
# Everything you would normally change is a toggle or a list in the CONFIG
# block below. Scalars also accept an environment override (e.g.
# `RUN_SCALING=0 ./run_eval.sh`) so you can flip behaviour without editing.
#
# Usage:
#   ./run_eval.sh
#   ENABLE_GPU_PROFILING=1 ./run_eval.sh
#   DRY_RUN=1 ./run_eval.sh          # print the plan, run nothing

set -uo pipefail   # NOT -e: one failing run must not abort the whole sweep

# ===========================================================================
#  CONFIG  -  flip 0/1 toggles or edit the lists/paths
# ===========================================================================

# ---- What to run -------------------------------------------------------
RUN_QUALITY="${RUN_QUALITY:-1}"            # group 4 sweep (HPWL/overflow/...)
RUN_SCALING="${RUN_SCALING:-1}"            # group 5 sweep (timing vs grid size)
DRY_RUN="${DRY_RUN:-0}"                    # 1 = print plan only, run nothing

# ---- GPU profiling (group-5 GPU metrics) -------------------------------
# Samples nvidia-smi into gpu_profile.csv per run. Forces serial execution
# (a shared GPU cannot be profiled per-process while runs overlap).
# Gives utilisation.gpu (approx SM activity) and peak memory; true SM
# occupancy / FLOPs / per-stage breakdown still need Nsight or the torch
# profiler inside ml_infer.py.
ENABLE_GPU_PROFILING="${ENABLE_GPU_PROFILING:-0}"
GPU_SAMPLE_INTERVAL="${GPU_SAMPLE_INTERVAL:-0.5}"   # seconds
GPU_QUERY="timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw"

# ---- Binaries and paths ------------------------------------------------
OPENROAD_BIN="${OPENROAD_BIN:-./bin/openroad}"
BENCH_DIR="${BENCH_DIR:-../benchmark}"
OUT_DIR="${OUT_DIR:-./eval_data}"
EVAL_TCL="${EVAL_TCL:-./evaluate.tcl}"

# Directory OpenROAD is launched from. MLSolver resolves ml_infer.py relative
# to this CWD, so it must match where the ML solver works interactively
# (your build dir). Absolute paths above are unaffected by this cd.
LAUNCH_DIR="${LAUNCH_DIR:-/OpenROAD-dev/OpenROAD/build}"

# ---- Solver selection --------------------------------------------------
# shellcheck disable=SC2206
SOLVERS=(${SOLVERS:-fft ml})                  # compared backends (env-overridable)
ML_FLAG="${ML_FLAG:--use_ml_solver}"       # backend-select flag
ML_MODEL="${ML_MODEL:-/OpenROAD-dev/OpenROAD/src/gpl/src/models/checkpoint_512_256_128_synth_holdout_pre_foce_lossD.pt}"
COARSE_GRID="${COARSE_GRID:-256}"          # model coarse grid; divisor = GRID/COARSE_GRID

# ---- Quality sweep (group 4): every design, both solvers, one grid -----
# shellcheck disable=SC2206
QUALITY_DESIGNS=(${QUALITY_DESIGNS:-1 2 3 4 5 6 7 8 9})
QUALITY_GRID="${QUALITY_GRID:-512}"
QUALITY_UTIL="${QUALITY_UTIL:-0.70}"
QUALITY_DENSITY="${QUALITY_DENSITY:-0.80}"

# ---- Scaling sweep (group 5): few designs, both solvers, many grids ----
# shellcheck disable=SC2206
SCALING_DESIGNS=(${SCALING_DESIGNS:-1 5 9})
# shellcheck disable=SC2206
SCALING_GRIDS=(${SCALING_GRIDS:-256 512 1024 2048 4096})
SCALING_UTIL="${SCALING_UTIL:-0.70}"
SCALING_DENSITY="${SCALING_DENSITY:-0.80}"

# ---- Execution / placement options -------------------------------------
WRITE_DEF="${WRITE_DEF:-1}"                # placed DEF per run (group-4 heatmaps)
MAX_ITERS="${MAX_ITERS:-0}"               # 0 = converge; >0 caps iters (timing)
ITER_FLAG="${ITER_FLAG:--max_iter}"        # verify this option name for your build
# MLSolver writes per-iteration timing to this fixed path (hardcoded in
# mlSolver.cpp). It is global/append-only, so the driver clears it before each
# ML run and copies it into the run dir after, tagged with the run.
ML_TIMING_LOG="${ML_TIMING_LOG:-/tmp/mlsolver_timing.log}"

# Parallelism (applies ONLY to non-timing FFT quality runs). ML runs, the
# whole scaling sweep, profiled runs, and grids >= the threshold are forced
# serial so timing/GPU data stays clean.
MAX_PARALLEL="${MAX_PARALLEL:-2}"
SERIAL_GRID_THRESHOLD="${SERIAL_GRID_THRESHOLD:-1024}"

# ===========================================================================
#  End of CONFIG
# ===========================================================================

OPENROAD_BIN="$(realpath -m "$OPENROAD_BIN")"
BENCH_DIR="$(realpath -m "$BENCH_DIR")"
OUT_DIR="$(realpath -m "$OUT_DIR")"
EVAL_TCL="$(realpath -m "$EVAL_TCL")"
mkdir -p "$OUT_DIR"

DRIVER_CSV="$OUT_DIR/driver_runs.csv"      # orchestration record (rc, paths)
[[ -f "$DRIVER_CSV" ]] || \
  echo "run_tag,design,solver,grid,util,exit_code,status,log,gpu_csv" > "$DRIVER_CSV"

# ---- validation ----------------------------------------------------------
if [[ "$DRY_RUN" -ne 1 ]]; then
    [[ -x "$OPENROAD_BIN" ]] || { echo "ERROR: OpenROAD not executable: $OPENROAD_BIN"; exit 1; }
    [[ -f "$EVAL_TCL"     ]] || { echo "ERROR: evaluate.tcl not found: $EVAL_TCL"; exit 1; }
    [[ -d "$LAUNCH_DIR"   ]] || { echo "ERROR: LAUNCH_DIR not a directory: $LAUNCH_DIR"; exit 1; }
fi
if [[ "$ENABLE_GPU_PROFILING" -eq 1 ]] && ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "WARN: ENABLE_GPU_PROFILING=1 but nvidia-smi not found - profiling disabled."
    ENABLE_GPU_PROFILING=0
fi

# ---- cleanup / signal handling -------------------------------------------
declare -a PIDS=()
CURRENT_SAMPLER_PID=""
cleanup() {
    [[ -n "${CURRENT_SAMPLER_PID:-}" ]] && kill "$CURRENT_SAMPLER_PID" 2>/dev/null || true
    for pid in "${PIDS[@]+"${PIDS[@]}"}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

# ---- helpers -------------------------------------------------------------
util_tag() { awk "BEGIN{printf \"%d\", ($1*100)+0.5}"; }

wait_for_slot() {
    while [[ ${#PIDS[@]} -ge $MAX_PARALLEL ]]; do
        local alive=()
        for pid in "${PIDS[@]+"${PIDS[@]}"}"; do
            kill -0 "$pid" 2>/dev/null && alive+=("$pid")
        done
        PIDS=("${alive[@]+"${alive[@]}"}")
        [[ ${#PIDS[@]} -ge $MAX_PARALLEL ]] && sleep 2
    done
    return 0
}
wait_all() { for pid in "${PIDS[@]+"${PIDS[@]}"}"; do wait "$pid" 2>/dev/null || true; done; PIDS=(); }

record_driver() { echo "$1" >> "$DRIVER_CSV"; }

# run_one  design util density grid solver
run_one() {
    local design="$1" util="$2" density="$3" grid="$4" solver="$5"
    local name="ispd18_test${design}"
    local ut; ut="$(util_tag "$util")"
    local run_tag="${name}_${solver}_g${grid}_u${ut}"
    local run_dir="$OUT_DIR/$run_tag"
    local log="$run_dir/place.log"
    local gpu_csv="$run_dir/gpu_profile.csv"

    if [[ "$DRY_RUN" -eq 1 ]]; then
        local cg="-"; [[ "$solver" == "ml" ]] && cg="$((grid/COARSE_GRID))"
        echo "[DRY] $run_tag  (density=$density solver=$solver ml_divisor=$cg profile=$ENABLE_GPU_PROFILING)"
        return 0
    fi

    if [[ -f "$run_dir/DONE" ]]; then
        echo "[SKIP] $run_tag - already completed"
        record_driver "$run_tag,$name,$solver,$grid,$util,0,skipped,$log,"
        return 0
    fi
    mkdir -p "$run_dir"

    # start GPU sampler (serial-only path, so the global pid is safe for the trap)
    local smpid=""
    local gpu_field=""
    if [[ "$ENABLE_GPU_PROFILING" -eq 1 ]]; then
        echo "timestamp,util_gpu_pct,util_mem_pct,mem_used_mb,mem_total_mb,power_w" > "$gpu_csv"
        { while true; do
            nvidia-smi --query-gpu="$GPU_QUERY" --format=csv,noheader,nounits >> "$gpu_csv" 2>/dev/null
            sleep "$GPU_SAMPLE_INTERVAL"
          done; } &
        smpid=$!
        CURRENT_SAMPLER_PID="$smpid"
        gpu_field="$gpu_csv"
    fi

    # Per-run MLSolver timing: clear the shared (global, append-only) log
    # before an ML run so only this run's lines are captured. FFT writes nothing.
    if [[ "$solver" == "ml" ]]; then : > "$ML_TIMING_LOG" 2>/dev/null || true; fi

    echo "[RUN] $run_tag  util=$util density=$density grid=${grid}x${grid} solver=$solver"
    (
        cd "$LAUNCH_DIR" || exit 97
        export DESIGN="$name" UTIL="$util" DENSITY="$density" GRID="$grid" \
               SOLVER="$solver" ML_FLAG="$ML_FLAG" ML_MODEL="$ML_MODEL" \
               COARSE_GRID="$COARSE_GRID" \
               MAX_ITERS="$MAX_ITERS" ITER_FLAG="$ITER_FLAG" WRITE_DEF="$WRITE_DEF" \
               OUT_DIR="$OUT_DIR" RUN_DIR="$run_dir" BENCH_DIR="$BENCH_DIR"
        "$OPENROAD_BIN" -no_init -exit "$EVAL_TCL"
    ) &> "$log"
    local rc=$?

    if [[ -n "$smpid" ]]; then
        kill "$smpid" 2>/dev/null || true
        wait "$smpid" 2>/dev/null || true
        CURRENT_SAMPLER_PID=""
    fi

    # Capture this ML run's per-iteration timing into its own dir, tagged so it
    # is self-identifying even if files are later concatenated.
    if [[ "$solver" == "ml" && -s "$ML_TIMING_LOG" ]]; then
        { echo "# run_tag=$run_tag grid=$grid coarse=$COARSE_GRID divisor=$((grid/COARSE_GRID))"
          cat "$ML_TIMING_LOG"; } > "$run_dir/mlsolver_timing.log"
    fi

    local status="ok"
    # evaluate.tcl writes the DONE marker only on a clean placement
    [[ $rc -eq 0 && -f "$run_dir/DONE" ]] || status="failed"
    record_driver "$run_tag,$name,$solver,$grid,$util,$rc,$status,$log,$gpu_field"
    if [[ "$status" == "ok" ]]; then echo "[OK]   $run_tag"
    else echo "[FAIL] $run_tag (rc=$rc) - see $log"; fi
}

# decide serial vs background, then dispatch
# launch  force_serial design util density grid solver
launch() {
    local force_serial="$1"; shift
    local grid="$4" solver="$5"
    local serial=0
    if [[ "$force_serial" -eq 1 ]] || \
       [[ "$ENABLE_GPU_PROFILING" -eq 1 ]] || \
       [[ "$solver" == "ml" ]] || \
       [[ "$grid" -ge "$SERIAL_GRID_THRESHOLD" ]]; then
        serial=1
    fi
    if [[ "$serial" -eq 1 ]]; then
        run_one "$@"
    else
        wait_for_slot
        run_one "$@" &
        PIDS+=($!)
    fi
}

# ===========================================================================
#  Plan banner
# ===========================================================================
echo "=== run_eval.sh ==="
echo "  OpenROAD     : $OPENROAD_BIN"
echo "  Launch dir   : $LAUNCH_DIR"
echo "  Benchmarks   : $BENCH_DIR"
echo "  Output       : $OUT_DIR"
echo "  Solvers      : ${SOLVERS[*]}   (ML_FLAG='$ML_FLAG')"
echo "  ML model     : $ML_MODEL"
echo "  Coarse grid  : $COARSE_GRID  (ml_lr_divisor = grid / $COARSE_GRID)"
echo "  Quality (g4) : ${RUN_QUALITY}  designs=[${QUALITY_DESIGNS[*]}] grid=$QUALITY_GRID"
echo "  Scaling (g5) : ${RUN_SCALING}  designs=[${SCALING_DESIGNS[*]}] grids=[${SCALING_GRIDS[*]}]"
echo "  GPU profile  : ${ENABLE_GPU_PROFILING}  (interval ${GPU_SAMPLE_INTERVAL}s)"
echo "  Parallel     : ${MAX_PARALLEL}  (serial >= ${SERIAL_GRID_THRESHOLD}, ML, profiled, scaling)"
echo "  Dry run      : ${DRY_RUN}"
echo ""

# ===========================================================================
#  Group 4 - placement quality (timing not the goal; FFT small grids may run
#  in parallel, everything else serial)
# ===========================================================================
if [[ "$RUN_QUALITY" -eq 1 ]]; then
    echo "--- Group 4: placement quality ---"
    for d in "${QUALITY_DESIGNS[@]}"; do
        for s in "${SOLVERS[@]}"; do
            launch 0 "$d" "$QUALITY_UTIL" "$QUALITY_DENSITY" "$QUALITY_GRID" "$s"
        done
    done
    wait_all
fi

# ===========================================================================
#  Group 5 - runtime / scaling (timing IS the goal; always serial)
# ===========================================================================
if [[ "$RUN_SCALING" -eq 1 ]]; then
    echo "--- Group 5: runtime / scaling ---"
    for d in "${SCALING_DESIGNS[@]}"; do
        for g in "${SCALING_GRIDS[@]}"; do
            for s in "${SOLVERS[@]}"; do
                launch 1 "$d" "$SCALING_UTIL" "$SCALING_DENSITY" "$g" "$s"
            done
        done
    done
fi

# ===========================================================================
#  Summary
# ===========================================================================
if [[ "$DRY_RUN" -eq 1 ]]; then echo ""; echo "Dry run complete (nothing executed)."; exit 0; fi

ok=$(grep -c ",ok,"      "$DRIVER_CSV" 2>/dev/null || true)
fail=$(grep -c ",failed," "$DRIVER_CSV" 2>/dev/null || true)
skip=$(grep -c ",skipped," "$DRIVER_CSV" 2>/dev/null || true)
echo ""
echo "=== Sweep complete ==="
echo "  OK       : $ok"
echo "  Failed   : $fail"
echo "  Skipped  : $skip"
echo "  Metrics  : $OUT_DIR/eval_results.csv   (written by evaluate.tcl)"
echo "  Driver   : $DRIVER_CSV"
if [[ "${fail:-0}" -gt 0 ]]; then
    echo ""
    echo "Failed runs:"
    grep ",failed," "$DRIVER_CSV" | awk -F, '{print "  " $1 "  (rc=" $6 ", " $8 ")"}'
fi