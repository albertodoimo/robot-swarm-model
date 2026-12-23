#!/bin/bash
# Create the uv environment (.venv) of this repository on an MPCDF login node.
#
# Run it on a login node, not in a job: only login nodes can reach the internet
# (PyPI, the Python download, the pynhhd git dependency on GitHub). On Viper,
# viper03i-viper06i give each user more cores and memory than viper01i/02i.
#
#     cd /u/$USER/robot-swarm-model && bash scripts/mpcdf/setup_env.sh
#
# Safe to run again (e.g. after git pull): uv only installs what changed.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REPO"

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "run this on a login node: compute nodes have no internet" >&2
    exit 1
fi

# logs/ must exist before sbatch: the jobs write their .out/.err files there
mkdir -p "$UV_CACHE_DIR" "$RUNS_ROOT/logs"

if ! command -v uv >/dev/null; then
    echo "== installing uv into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
echo "== $(uv --version)"

echo "== Python 3.12 (managed by uv, no module load needed)"
uv python install 3.12

echo "== installing the locked dependencies (no Jupyter/pytest dev group)"
# --frozen: install exactly uv.lock, never re-resolve on the cluster
uv sync --frozen --no-dev

echo "== checking the environment"
"$PY" scripts/mpcdf/check_env.py

echo "== disk usage"
echo ".venv: $(find .venv | wc -l) files, $(du -sh .venv | cut -f1)"
for fs in viper_u1 raven_u; do
    /usr/lpp/mmfs/bin/mmlsquota "$fs" 2>/dev/null && break
done || echo "(quota: run /usr/lpp/mmfs/bin/mmlsquota on your home file system)"

echo
echo "done. Next: sbatch scripts/mpcdf/verify.sbatch   (from $REPO)"
