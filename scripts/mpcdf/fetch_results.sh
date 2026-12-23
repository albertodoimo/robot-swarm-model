#!/bin/bash
# Copy the CSV results of one or more sweeps from MPCDF /ptmp to this PC.
# Run it on your PC, from the repository root.
#
#     bash scripts/mpcdf/fetch_results.sh <mpcdf_user> <local_dest> <run> [<run> ...]
#     bash scripts/mpcdf/fetch_results.sh jdoe ./viper_results grid_force_1234567
#     bash scripts/mpcdf/fetch_results.sh jdoe ./viper_results grid_seed134_123 grid_seed2345_124 ...
#
# <run> is a folder name in /ptmp/<mpcdf_user>/swarm_runs/ (printed at the end of
# the sweep job). Only *.csv, *.json, run_info.txt and .hydra/ are copied; the
# histories (data_file_storage/, ~50 MB per trial) and leftover pickles stay on the
# cluster. Re-running only copies what changed, so it also works during a sweep.
#
# With more than one run, their summary_all_jobs.csv are also merged into
# <local_dest>/summary_all_runs.csv with an extra "run" column (job ids start at
# 0 in every run, so "job id" alone is not unique).
#
# Options (environment variables):
#     MPCDF_HOST=viper01i.mpcdf.mpg.de   login node (Raven: raven01i.mpcdf.mpg.de)
#     MPCDF_GATE=gate1.mpcdf.mpg.de      gateway; set MPCDF_GATE= inside the MPG network
#     RSYNC_OPTS=--dry-run               extra rsync options
#
# Every new SSH connection asks for password + OTP (SSH keys are not allowed).
# All runs go through one rsync connection. To reuse one login for later calls
# too, add to ~/.ssh/config (not done by this script):
#     Host gate1.mpcdf.mpg.de viper*.mpcdf.mpg.de raven*.mpcdf.mpg.de
#         User <mpcdf_user>
#         ControlMaster auto
#         ControlPath ~/.ssh/cm-%r@%h:%p
#         ControlPersist 8h
set -euo pipefail

if [ $# -lt 3 ]; then
    sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi

USER_MPCDF=$1
DEST=$2
shift 2
RUNS=("$@")

HOST=${MPCDF_HOST:-viper01i.mpcdf.mpg.de}
GATE=${MPCDF_GATE-gate1.mpcdf.mpg.de}
REMOTE_ROOT="/ptmp/$USER_MPCDF/swarm_runs"

SSH_CMD="ssh"
[ -n "$GATE" ] && SSH_CMD="ssh -J $USER_MPCDF@$GATE"

# first source with user@host:, the others with a leading ":" reuse the connection
SOURCES=("$USER_MPCDF@$HOST:$REMOTE_ROOT/${RUNS[0]}")
for run in "${RUNS[@]:1}"; do
    SOURCES+=(":$REMOTE_ROOT/$run")
done

mkdir -p "$DEST"
# shellcheck disable=SC2086  # RSYNC_OPTS may hold several options
rsync -av --prune-empty-dirs ${RSYNC_OPTS:-} -e "$SSH_CMD" \
    --exclude='data_file_storage/' \
    --include='*/' \
    --include='*.csv' \
    --include='*.json' \
    --include='run_info.txt' \
    --include='.hydra/**' \
    --exclude='*' \
    "${SOURCES[@]}" "$DEST/"

for run in "${RUNS[@]}"; do
    f="$DEST/$run/summary_all_jobs.csv"
    if [ -f "$f" ]; then
        echo "$run: $(( $(wc -l < "$f") - 1 )) trials in summary_all_jobs.csv"
    else
        echo "$run: no summary_all_jobs.csv yet (sweep still running?)"
    fi
done

if [ ${#RUNS[@]} -gt 1 ]; then
    REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    PY="$REPO/.venv/bin/python"
    [ -x "$PY" ] || PY=python3
    "$PY" - "$DEST" "${RUNS[@]}" <<'EOF'
import sys
from pathlib import Path

import pandas as pd

dest, runs = Path(sys.argv[1]), sys.argv[2:]
parts = []
for run in runs:
    f = dest / run / "summary_all_jobs.csv"
    if f.exists():
        df = pd.read_csv(f)
        df.insert(0, "run", run)
        parts.append(df)
if parts:
    merged = pd.concat(parts, ignore_index=True)
    merged.to_csv(dest / "summary_all_runs.csv", index=False)
    print(f"merged {len(parts)} runs, {len(merged)} trials -> {dest / 'summary_all_runs.csv'}")
EOF
fi
