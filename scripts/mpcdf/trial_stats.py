"""Time the trials of a finished (mini) sweep and project the full grid on one node.

A trial starts when Hydra writes <job>/.hydra/overrides.yaml and ends when the
scoring writes <job>/timeseries_dataframe_job_*.csv (the summary csv is not used:
add_parameters_to_summary.py rewrites it later). sweep.sbatch hands every grid
point to the worker pool in one batch and each worker starts the next trial as
soon as it is free, so the run takes about (trials x mean trial) / workers, plus
up to one slowest trial for the last trials still running at the end.

Usage:
    .venv/bin/python scripts/mpcdf/trial_stats.py <sweep_dir> --workers 128 [extra Hydra overrides ...]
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


def projection(n_trials, workers, slowest, mean):
    """Wall time of n_trials on `workers` cores, handed out one trial at a time."""
    return n_trials * mean / workers + slowest


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep_dir")
    parser.add_argument("--workers", type=int, default=128, help="parallel trials (default 128 = one Viper node)")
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

    one_node = projection(n_grid, args.workers, slowest, mean)
    part_trials = math.ceil(n_grid / args.split)
    per_part = projection(part_trials, args.workers, slowest, mean)
    print(f"\nfull grid: {n_grid} trials, {args.workers} workers per node")
    print(f"  one node:            ~{fmt(one_node)}")
    print(f"  split over {args.split} nodes:  ~{fmt(per_part)} each ({part_trials} trials per job, "
          "see the split loop in scripts/mpcdf/sweep.sbatch)")
    print("  (estimates from the mean trial; a split job whose trials are slower than average takes longer)")

    if one_node <= budget:
        print(f"-> both fit the {HOURS_LIMIT:.0f} h limit")
    elif per_part <= budget:
        print(f"-> one node is too long for {HOURS_LIMIT:.0f} h: use the split run")
    else:
        print("-> too long even when split: use more parts (--split) or fewer grid values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
