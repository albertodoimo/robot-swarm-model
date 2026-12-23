#!/bin/bash -l
# Verify the uv environment on a compute node and size the production sweep.
#
#  1. checks the environment offline (compute nodes have no internet)
#  2. runs a mini sweep of 8 real trials, 8 in parallel, same overrides as sweep.sbatch
#  3. checks the score CSVs and merges them with add_parameters_to_summary.py
#  4. reports time and memory per trial and projects the full grid on one node
#
# Submit from the repository root, after scripts/mpcdf/setup_env.sh:
#     sbatch scripts/mpcdf/verify.sbatch
#     tail -f /ptmp/$USER/swarm_runs/logs/swarm_verify_<jobid>.out
#
# Projection for another node size (Viper: 128):
#     sbatch --export=ALL,WORKERS=128 scripts/mpcdf/verify.sbatch
#
# Shared CPU job, no GPU (Raven shared jobs: <= 36 CPUs, <= 120 GB).
#SBATCH --job-name=swarm_verify
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -o /ptmp/%u/swarm_runs/logs/%x_%j.out
#SBATCH -e /ptmp/%u/swarm_runs/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL

set -euo pipefail

if [ ! -f "$SLURM_SUBMIT_DIR/scripts/mpcdf/env.sh" ]; then
    echo "submit from the repository root (sbatch scripts/mpcdf/verify.sbatch)" >&2
    exit 1
fi
source "$SLURM_SUBMIT_DIR/scripts/mpcdf/env.sh"
cd "$REPO"

N=$SLURM_CPUS_PER_TASK
WORKERS=${WORKERS:-72}
OUT="$RUNS_ROOT/verify_$SLURM_JOB_ID"
mkdir -p "$OUT"  # the Optuna sqlite file is created before Hydra makes the folder

echo "== 1/4 environment on $(hostname), offline"
srun "$PY" scripts/mpcdf/check_env.py

echo
echo "== 2/4 mini sweep: $N trials, $N in parallel -> $OUT"
TIMER=()
if [ -x /usr/bin/time ]; then
    TIMER=(/usr/bin/time -v -o "$OUT/time_v.txt")
fi
START=$(date +%s)
srun "${TIMER[@]}" "$PY" src/robot-swarm-model/run_simulation/run_simulation_for_optima.py \
    hydra.sweep.dir="$OUT" \
    "hydra.sweeper.storage='sqlite:///$OUT/study.db'" \
    hydra.sweeper.study_name=verify \
    hydra.sweeper.n_trials="$N" \
    hydra.sweeper.n_jobs="$N" \
    hydra.launcher.n_jobs="$N"
echo "mini sweep took $(( ($(date +%s) - START) / 60 )) min"

echo
echo "== 3/4 score files"
N_SUMMARY=$(find "$OUT" -mindepth 2 -maxdepth 2 -name 'summary_dataframe_job_*.csv' | wc -l)
echo "$N_SUMMARY of $N trials wrote summary_dataframe_job_*.csv"
# timing first: add_parameters_to_summary.py rewrites the summary csv files
"$PY" scripts/mpcdf/trial_stats.py "$OUT" --workers "$WORKERS"
"$PY" src/robot-swarm-model/io/post_processing_sweepers/add_parameters_to_summary.py \
    "$OUT" --min-age-minutes 0 \
    || echo "WARNING: merge failed (it skips trials with distance travelled < 10 m; all may have crashed)"
[ -f "$OUT/summary_all_jobs.csv" ] && echo "summary_all_jobs.csv: $(( $(wc -l < "$OUT/summary_all_jobs.csv") - 1 )) rows"

echo
echo "== 4/4 memory"
if [ -f "$OUT/time_v.txt" ]; then
    PEAK_KB=$(awk -F': ' '/Maximum resident set size/ {print $2}' "$OUT/time_v.txt")
    echo "largest single process (one worker): $(( PEAK_KB / 1024 )) MB"
fi
sacct -j "$SLURM_JOB_ID" -n -P --format=JobID,Elapsed,MaxRSS | sed 's/^/sacct: /' || true
NODE_GB=240
echo "budget per trial with $WORKERS workers on a ${NODE_GB} GB node: $(( NODE_GB * 1024 / WORKERS )) MB"
echo "if one worker needs more: add '#SBATCH --mem=500000' to sweep.sbatch (64 Raven nodes with 500 GB)"
echo "or lower --cpus-per-task there."

echo
echo "verify done: $OUT"
[ "$N_SUMMARY" -gt 0 ]
