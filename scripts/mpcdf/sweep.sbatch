#!/bin/bash -l
# Production grid sweep (run_simulation_for_optima.py + optimization_config.yaml)
# on one whole CPU node, one trial per core.
#
# Submit from the repository root, after verify.sbatch:
#     sbatch scripts/mpcdf/sweep.sbatch                                # full grid
#     sbatch --export=ALL,NAME=grid_force_3 scripts/mpcdf/sweep.sbatch # other run name
#
# Split run, if verify.sbatch says the full grid does not fit in 24 h: one job per
# repulsion threshold, all running at the same time (limit: 8 running jobs).
# Use choice(value), not value: a plain value does not shrink the Optuna grid.
#     for r in 99 102 105 108 111; do
#         sbatch --export=ALL,NAME=grid_rep$r,EXTRA_OVERRIDES="agents.SPL_THRESHOLD_FOR_REPULSION=choice($r)" \
#             scripts/mpcdf/sweep.sbatch
#     done
#
# Output: /ptmp/$USER/swarm_runs/<NAME>_<jobid>/   (purged after 12 weeks unused)
#   <trial>/summary_dataframe_job_*.csv, timeseries_dataframe_job_*.csv, parameters_used.json
#   summary_all_jobs.csv    all trials merged, with their parameters
#   data_file_storage/      ~50 MB history per trial, stays on the cluster
#   study.db, run_info.txt  Optuna study; commit and packages of this run
# Fetch the CSVs to your PC with scripts/mpcdf/fetch_results.sh.
#
# Raven CPU node: 72 cores (Intel Ice Lake), 256 GB (240 GB usable). No GPU: the
# simulation does not use one, and GPU time is accounted 4x.
# More memory per trial: add  #SBATCH --mem=500000  (64 Raven nodes with 500 GB).
# Viper-CPU: set --cpus-per-task=128 (512 GB nodes); nothing else changes.
#SBATCH --job-name=swarm_sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=24:00:00
#SBATCH -o /ptmp/%u/swarm_runs/logs/%x_%j.out
#SBATCH -e /ptmp/%u/swarm_runs/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL

set -euo pipefail

if [ ! -f "$SLURM_SUBMIT_DIR/scripts/mpcdf/env.sh" ]; then
    echo "submit from the repository root (sbatch scripts/mpcdf/sweep.sbatch)" >&2
    exit 1
fi
source "$SLURM_SUBMIT_DIR/scripts/mpcdf/env.sh"
cd "$REPO"

NAME=${NAME:-grid_force}
# several overrides separated by spaces; word splitting is intended
read -r -a EXTRA <<< "${EXTRA_OVERRIDES:-}"
N=$SLURM_CPUS_PER_TASK
OUT="$RUNS_ROOT/${NAME}_$SLURM_JOB_ID"
mkdir -p "$OUT"  # the Optuna sqlite file is created before Hydra makes the folder

{
    echo "job        $SLURM_JOB_ID on $(hostname), $N workers, started $(date -Iseconds)"
    echo "name       $NAME"
    echo "overrides  ${EXTRA[*]:-none}"
    echo "commit     $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "changes    $(git status --porcelain 2>/dev/null | wc -l) uncommitted files"
    git status --porcelain 2>/dev/null | sed 's/^/           /' || true
    echo "packages"
    "$PY" -c "import importlib.metadata as m; print('\n'.join(sorted(f'           {d.name}=={d.version}' for d in m.distributions())))"
} > "$OUT/run_info.txt"
head -5 "$OUT/run_info.txt"

echo "== environment"
"$PY" scripts/mpcdf/check_env.py "${EXTRA[@]}" | tail -3

echo "== sweep -> $OUT"
START=$(date +%s)
srun "$PY" src/robot-swarm-model/run_simulation/run_simulation_for_optima.py \
    hydra.sweep.dir="$OUT" \
    "hydra.sweeper.storage='sqlite:///$OUT/study.db'" \
    hydra.sweeper.study_name="$NAME" \
    hydra.sweeper.n_jobs="$N" \
    hydra.launcher.n_jobs="$N" \
    "${EXTRA[@]}"
echo "sweep took $(( ($(date +%s) - START) / 60 )) min"

echo "== merge scores and parameters -> $OUT/summary_all_jobs.csv"
"$PY" scripts/mpcdf/trial_stats.py "$OUT" --workers "$N" "${EXTRA[@]}" \
    | grep -E "trials: mean|unfinished|skipped" || true
"$PY" src/robot-swarm-model/io/post_processing_sweepers/add_parameters_to_summary.py \
    "$OUT" --min-age-minutes 0

echo "== remove leftover pickles inside the trial folders (histories in data_file_storage/ stay)"
"$PY" scripts/cleanup_job_pickles.py "$OUT" --delete --min-age-minutes 0

echo "done $(date -Iseconds): $OUT"
