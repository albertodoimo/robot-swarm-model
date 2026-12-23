"""Time the trials of a finished (mini) sweep and project the full grid on one node.

A trial starts when Hydra writes <job>/.hydra/overrides.yaml and ends when the
scoring writes <job>/timeseries_dataframe_job_*.csv (the summary csv is not used:
add_parameters_to_summary.py rewrites it later). The joblib launcher starts a
new batch only when every trial of the previous batch is done, so a batch lasts
as long as its slowest trial: the projection uses the slowest measured trial.

Usage:
    .venv/bin/python scripts/mpcdf/trial_stats.py <sweep_dir> --workers 72 [extra Hydra overrides ...]
"""

import argparse
import math
import sys
from pathlib import Path

HOURS_LIMIT = 24.0
SAFETY = 0.8  # leave 20% of the wall time for start-up, merge and slower trials


def trial_durations(sweep_dir):
    durations, unfinished, inconsistent = {}, [], []
    for job_dir in sorted(Path(sweep_dir).iterdir(), key=lambda p: p.name):
        if not (job_dir.is_dir() and job_dir.name.isdigit()):
            continue
        start = job_dir / ".hydra" / "overrides.yaml"
        ends = list(job_dir.glob("timeseries_dataframe_job_*.csv"))
        if not (start.exists() and ends):
            unfinished.append(job_dir.name)
            continue
        duration = max(f.stat().st_mtime for f in ends) - start.stat().st_mtime
        if duration <= 0:
            # .hydra rewritten by a later run into the same folder
            inconsistent.append(job_dir.name)
            continue
        durations[job_dir.name] = duration
    return durations, unfinished, inconsistent


def fmt(seconds):
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"


def projection(n_grid, workers, slowest, mean):
    batches = math.ceil(n_grid / workers)
    return batches, batches * slowest, batches * mean


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep_dir")
    parser.add_argument("--workers", type=int, default=72, help="parallel trials (default 72 = one Raven node)")
    parser.add_argument("--split", type=int, default=5, help="number of jobs of the split run (default 5)")
    args, extra_overrides = parser.parse_known_args()

    durations, unfinished, inconsistent = trial_durations(args.sweep_dir)
    if unfinished:
        print(f"unfinished (no timeseries csv): {', '.join(unfinished)}")
    if inconsistent:
        print(f"skipped, .hydra newer than the csv: {', '.join(inconsistent)}")
    if not durations:
        print(f"no timed trial in {args.sweep_dir}")
        return 1
    for name, d in sorted(durations.items(), key=lambda kv: int(kv[0])):
        print(f"trial {name:>4}: {fmt(d)}")

    slowest = max(durations.values())
    mean = sum(durations.values()) / len(durations)
    print(f"\n{len(durations)} trials: mean {fmt(mean)}, slowest {fmt(slowest)}")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_env import CONFIG_DIR, CONFIG_NAME, grid_size
    from omegaconf import OmegaConf

    params = OmegaConf.load(CONFIG_DIR / f"{CONFIG_NAME}.yaml").hydra.sweeper.params
    n_grid = grid_size(params, extra_overrides)
    budget = HOURS_LIMIT * 3600 * SAFETY

    batches, worst, typical = projection(n_grid, args.workers, slowest, mean)
    print(f"\nfull grid: {n_grid} trials, {args.workers} workers -> {batches} batches")
    print(f"  projected {fmt(worst)} (slowest trial per batch), {fmt(typical)} (mean trial per batch)")

    if worst <= budget:
        print(f"-> fits one job ({HOURS_LIMIT:.0f} h limit): sbatch scripts/mpcdf/sweep.sbatch")
        return 0

    part_batches, part_worst, _ = projection(math.ceil(n_grid / args.split), args.workers, slowest, mean)
    print(f"-> too long for one job. Split into {args.split} jobs of ~{math.ceil(n_grid / args.split)} trials "
          f"({part_batches} batches, ~{fmt(part_worst)} each): see the split loop in scripts/mpcdf/sweep.sbatch")
    if part_worst > budget:
        print("   still too long per job: use more parts or fewer grid values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
