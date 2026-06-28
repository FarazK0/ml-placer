# evaluate.tcl - evaluation-run recipe for the ML density solver
#
# Collects the OpenROAD-side data behind checklist groups 4 (placement
# quality) and 5 (runtime / scaling). One invocation runs ONE
# (design, grid, solver) configuration and appends a single metric row.
#
# WHAT THIS SCRIPT COLLECTS
#   Group 4 (quality):
#     - placement completion / legality  -> recorded as status
#     - placed DEF per run                -> for cell-density heatmaps
#     - HPWL, overflow, iterations, and the convergence trajectory
#       -> printed per iteration by the placer into the run log
#          (capture stdout to a log file; see the driver sketch below)
#   Group 5 (runtime / scaling):
#     - total wall-clock per run          -> measured here, written to CSV
#     - per-iteration solve time          -> from the run log, IF your
#                                            MLSolver instrumentation prints it
#
# WHAT THIS SCRIPT CANNOT COLLECT (needs the Python harness / a profiler)
#   - GPU SM utilisation, achieved occupancy, memory-bandwidth utilisation
#   - model FLOPs / arithmetic intensity
#   - per-stage breakdown (IPC transfer, channel build, inference, blend)
#   - peak GPU memory vs grid size
#   Instrument these in ml_infer.py / MLSolver, or sample with nvidia-smi /
#   Nsight / the torch profiler around the model process.
#
# SAFETY (large sweeps)
#   - Does NOT enable the per-iteration grid CSV dumps used for training.
#     Evaluation needs only the lightweight metrics above, so 4096^2 runs
#     stay cheap. Do NOT set the training dump flag/env when running this.
#   - One run per invocation: drive it with one OpenROAD process per run so
#     memory is released between runs and a single OOM/crash cannot abort
#     the whole sweep. A `catch` records a failure and exits 0 regardless.
#   - A DONE marker per run dir allows resuming an interrupted sweep.
#
# CONFIGURATION (environment variables; defaults shown)
#   BENCH_DIR   ../benchmark
#   OUT_DIR     ./eval_data
#   DESIGN      ispd18_test1
#   UTIL        0.70        utilisation for initialize_floorplan
#   DENSITY     0.80        target density for global_placement
#   GRID        512         primary bin grid count (fine grid)
#   SOLVER      fft         fft | ml
#   ML_FLAG     -use_ml_solver        backend-select flag
#   ML_MODEL    .../checkpoint_*.pt   checkpoint passed via -ml_model_path
#   COARSE_GRID 256         model's coarse grid; the placer's -ml_lr_divisor
#                           is derived as GRID / COARSE_GRID so the coarse
#                           grid stays fixed as GRID sweeps (scaling runs)
#   MAX_ITERS   0           0 = run to convergence; >0 caps iterations
#   ITER_FLAG   -max_iter         <-- verify this option name for your build
#   WRITE_DEF   1           1 = write placed DEF (for heatmaps), 0 = skip
#   RUN_DIR     <OUT_DIR>/<run_tag>   override the per-run directory
# ---------------------------------------------------------------------------

proc getenv {name default} {
    # Treat an exported-but-empty value as unset so the default applies.
    if {[info exists ::env($name)] && [string trim $::env($name)] ne ""} {
        return $::env($name)
    }
    return $default
}

set BENCH_DIR    [getenv BENCH_DIR    "../benchmark"]
set OUT_DIR      [getenv OUT_DIR      "./eval_data"]
set DESIGN       [getenv DESIGN       "ispd18_test1"]
set UTIL         [getenv UTIL         "0.70"]
set DENSITY      [getenv DENSITY      "0.80"]
set GRID         [getenv GRID         "512"]
set SOLVER       [getenv SOLVER       "fft"]
set MAX_ITERS    [getenv MAX_ITERS    "0"]
set ITER_FLAG    [getenv ITER_FLAG    "-max_iter"]
set WRITE_DEF    [getenv WRITE_DEF    "1"]

# ML backend (real flags from your inference invocation)
set ML_FLAG      [getenv ML_FLAG      "-use_ml_solver"]
set ML_MODEL     [getenv ML_MODEL     "/OpenROAD-dev/OpenROAD/src/gpl/src/models/checkpoint_512_256_128_synth_holdout_pre_foce_lossD.pt"]

# Coarse grid control. The model expects a fixed coarse grid (the training
# resolution, 256). The placer sets it via -ml_lr_divisor = fine / coarse, so
# the divisor must scale with the fine grid to keep the coarse grid constant
# across the scaling sweep. Set COARSE_GRID, the divisor is derived.
set COARSE_GRID  [getenv COARSE_GRID  "256"]
set ML_LR_DIVISOR [expr {$GRID / $COARSE_GRID}]
if {$ML_LR_DIVISOR < 1} { set ML_LR_DIVISOR 1 }
if {[expr {$GRID % $COARSE_GRID}] != 0} {
    puts "WARN: GRID ($GRID) not a multiple of COARSE_GRID ($COARSE_GRID); coarse grid will be [expr {$GRID / $ML_LR_DIVISOR}], not $COARSE_GRID"
}

# ---------------------------------------------------------------------------
# Solver selection
#   FFT baseline : no extra options
#   ML solver    : -use_ml_solver -ml_model_path <ckpt> -ml_lr_divisor <d>
# ---------------------------------------------------------------------------
set SOLVER_OPTS {}
switch -- $SOLVER {
    fft { set SOLVER_OPTS {} }
    ml  {
        # Resolve to an absolute path (MLSolver derives ml_infer.py from the
        # model's directory) and fail loudly here rather than handing the
        # solver an empty or missing path.
        set ML_MODEL [file normalize $ML_MODEL]
        set ml_script [file join [file dirname $ML_MODEL] "ml_infer.py"]
        if {![file exists $ML_MODEL]} {
            puts "ERROR: ML model not found: '$ML_MODEL'"
            puts "       set ML_MODEL to your checkpoint (absolute path)."
            exit 1
        }
        if {![file exists $ml_script]} {
            puts "ERROR: ml_infer.py not found next to the model: '$ml_script'"
            exit 1
        }
        set SOLVER_OPTS [list {*}$ML_FLAG -ml_model_path $ML_MODEL -ml_lr_divisor $ML_LR_DIVISOR]
    }
    default {
        puts "ERROR: SOLVER must be 'fft' or 'ml' (got '$SOLVER')"
        exit 1
    }
}

# Optional iteration cap for timing-only sweeps.
set ITER_OPTS {}
if {$MAX_ITERS > 0} {
    set ITER_OPTS "$ITER_FLAG $MAX_ITERS"
}

# ---------------------------------------------------------------------------
# Paths and bookkeeping
# ---------------------------------------------------------------------------
set util_tag [expr {int(round($UTIL * 100))}]
set run_tag  "${DESIGN}_${SOLVER}_g${GRID}_u${util_tag}"
set run_dir  [getenv RUN_DIR [file join $OUT_DIR $run_tag]]

file mkdir $OUT_DIR
file mkdir $run_dir

set lef [file join $BENCH_DIR $DESIGN "${DESIGN}.input.lef"]
set def [file join $BENCH_DIR $DESIGN "${DESIGN}.input.def"]

set results_csv [file join $OUT_DIR "eval_results.csv"]
set done_marker [file join $run_dir "DONE"]

# Resume: skip a run that already finished cleanly
if {[file exists $done_marker]} {
    puts "\[SKIP\] $run_tag - already completed"
    exit 0
}

# Write the results header once (only if the file does not yet exist)
if {![file exists $results_csv]} {
    set fh [open $results_csv w]
    puts $fh "run_tag,design,solver,utilisation,density,grid,coarse_grid,ml_lr_divisor,wall_clock_ms,status"
    close $fh
}

proc record {results_csv row} {
    # One line per run: tiny, and append-safe enough for a parallel driver.
    set fh [open $results_csv a]
    puts $fh $row
    close $fh
}

# ---------------------------------------------------------------------------
# Build the global_placement command as a list so optional flags splice in
# cleanly. This mirrors the real inference call:
#   global_placement -density D -bin_grid_count G \
#       -use_ml_solver -ml_model_path <ckpt> -ml_lr_divisor <d>
# The FFT baseline omits the ML options. Both solvers share the same base
# options so only the solver differs.
# ---------------------------------------------------------------------------
set gp_cmd [list global_placement \
    -density $DENSITY \
    -bin_grid_count $GRID]
foreach opt $SOLVER_OPTS { lappend gp_cmd $opt }
foreach opt $ITER_OPTS   { lappend gp_cmd $opt }

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
read_lef $lef
read_def $def

initialize_floorplan \
    -utilization $UTIL \
    -site CoreSite \
    -core_space 10

# Time the full global placement. Per-iteration HPWL, overflow and solve
# time are emitted by the placer/instrumentation into stdout (the run log),
# which is the source for the trajectory and per-iteration-timing data.
set coarse_actual [expr {$SOLVER eq "ml" ? $GRID / $ML_LR_DIVISOR : "-"}]
set divisor_field [expr {$SOLVER eq "ml" ? $ML_LR_DIVISOR : "-"}]
if {$SOLVER eq "ml"} {
    puts "\[RUN\] $run_tag  util=$UTIL density=$DENSITY grid=${GRID}x${GRID} coarse=${coarse_actual} (divisor $ML_LR_DIVISOR) solver=ml"
} else {
    puts "\[RUN\] $run_tag  util=$UTIL density=$DENSITY grid=${GRID}x${GRID} solver=fft"
}
set t0 [clock milliseconds]
set status "ok"
if {[catch { {*}$gp_cmd } err]} {
    set status "failed"
    puts "\[ERR\] $run_tag : $err"
}
set t1 [clock milliseconds]
set wall [expr {$t1 - $t0}]

# Placed DEF for group-4 cell-density heatmaps (per run, modest size).
if {$status eq "ok" && $WRITE_DEF} {
    catch { write_def [file join $run_dir "${run_tag}.placed.def"] }
}

record $results_csv "$run_tag,$DESIGN,$SOLVER,$UTIL,$DENSITY,$GRID,$coarse_actual,$divisor_field,$wall,$status"

if {$status eq "ok"} {
    set fh [open $done_marker w]; puts $fh [clock seconds]; close $fh
    puts "\[OK\] $run_tag  wall_clock=${wall} ms"
} else {
    puts "\[FAIL\] $run_tag recorded (status=failed)"
}

exit 0

# ===========================================================================
# DRIVER SKETCH (run separately; one OpenROAD process per run)
#
#   #!/usr/bin/env bash
#   set -uo pipefail
#   OPENROAD="${OPENROAD_BIN:-./bin/openroad}"
#   export BENCH_DIR=../benchmark OUT_DIR=./eval_data
#   export ML_FLAG="-use_ml_solver"          # <-- your real flag
#
#   run () {  # design util density grid solver
#     export DESIGN="ispd18_test$1" UTIL="$2" DENSITY="$3" GRID="$4" SOLVER="$5"
#     local tag="${DESIGN}_${SOLVER}_g${GRID}_u$(printf '%.0f' "$(echo "$2*100"|bc)")"
#     export RUN_DIR="${OUT_DIR}/${tag}"; mkdir -p "$RUN_DIR"
#     "$OPENROAD" -no_init -exit evaluate.tcl &> "${RUN_DIR}/place.log" || true
#   }
#
#   # Group 4 (quality): every design, FFT vs ML, at the standard grid.
#   for d in 1 2 3 4 5 6 7 8 9; do
#     for s in fft ml; do run "$d" 0.70 0.80 512 "$s"; done
#   done
#
#   # Group 5 (scaling): a few designs, FFT vs ML, across grid sizes.
#   # Run the large grids serially (no & / MAX_PARALLEL=1) to avoid OOM.
#   for d in 1 5 9; do
#     for g in 256 512 1024 2048 4096; do
#       for s in fft ml; do run "$d" 0.70 0.80 "$g" "$s"; done
#     done
#   done
# ===========================================================================