# Shared settings for the MPCDF (Raven / Viper) scripts in this folder.
# Source it, do not run it:  source scripts/mpcdf/env.sh
#
# /u     (home): code and .venv. Permanent; Raven quota 2.5 TB and 1M files.
# /ptmp        : job output, Optuna study, uv cache. No quota, but files not
#                accessed for 12 weeks are deleted automatically.

# repository root, from the location of this file (works inside Slurm jobs too)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO

export PY="$REPO/.venv/bin/python"
export RUNS_ROOT="/ptmp/$USER/swarm_runs"

# uv: keep the many small cache files off /u. The cache is on another file
# system than .venv, so packages are copied instead of hard-linked.
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="/ptmp/$USER/uv-cache"
export UV_LINK_MODE=copy

# one thread per process: the parallelism comes from the Hydra joblib workers,
# nested BLAS/OpenMP threads would oversubscribe the cores
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export MPLBACKEND=Agg      # no display on compute nodes
export PYTHONUNBUFFERED=1  # print() shows up in the Slurm .out file right away

# compute nodes have no internet: never let uv try to download anything there
if [ -n "${SLURM_JOB_ID:-}" ]; then
    export UV_OFFLINE=1
fi
