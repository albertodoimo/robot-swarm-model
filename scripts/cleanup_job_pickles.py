"""Delete the .pkl / .pkl.gz files left inside finished single-job folders of a sweep.

Trials that return early (e.g. np.inf) skip the cleanup in
run_simulation_for_optima.py, leaving history_dump_*.pkl.gz and *_initial.pkl
behind. Their scores are already in the summary/timeseries CSVs, and the full
history is kept in <sweep>/data_file_storage/, which this script never touches.

Safety rules, so it can run while a sweep is still going:
  * only numbered job folders directly inside the sweep folder are scanned
  * a job counts as finished only if it has a summary_dataframe_*.csv
  * jobs with any file changed in the last --min-age-minutes are skipped

Usage (dry run by default, nothing is deleted):
    python scripts/cleanup_job_pickles.py optimization_results_2026_12_7
    python scripts/cleanup_job_pickles.py optimization_results_2026_12_7 --delete
"""

import argparse
import time
from pathlib import Path


def find_job_pickles(sweep_dir: Path, min_age_s: float):
    now = time.time()
    to_delete, skipped_running, skipped_recent = [], [], []

    for job_dir in sorted(sweep_dir.iterdir(), key=lambda p: p.name):
        if not (job_dir.is_dir() and job_dir.name.isdigit()):
            continue
        pickles = [
            f
            for f in job_dir.iterdir()
            if f.is_file() and (f.name.endswith(".pkl") or f.name.endswith(".pkl.gz"))
        ]
        if not pickles:
            continue
        if not any(job_dir.glob("summary_dataframe_*.csv")):
            skipped_running.append(job_dir)
            continue
        newest = max(f.stat().st_mtime for f in job_dir.iterdir())
        if now - newest < min_age_s:
            skipped_recent.append(job_dir)
            continue
        to_delete.extend(pickles)

    return to_delete, skipped_running, skipped_recent


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep_dir", type=Path, help="sweep output folder")
    parser.add_argument(
        "--delete", action="store_true", help="actually delete (default: dry run)"
    )
    parser.add_argument(
        "--min-age-minutes",
        type=float,
        default=60,
        help="skip jobs with files changed more recently than this (default 60)",
    )
    args = parser.parse_args()

    if not args.sweep_dir.is_dir():
        parser.error(f"not a folder: {args.sweep_dir}")

    files, running, recent = find_job_pickles(
        args.sweep_dir, args.min_age_minutes * 60
    )
    total_bytes = sum(f.stat().st_size for f in files)
    n_jobs = len({f.parent for f in files})

    print(f"finished jobs with pickles: {n_jobs}")
    print(f"pickle files: {len(files)} ({total_bytes / 1e9:.1f} GB)")
    print(f"skipped, no summary yet (running/crashed): {len(running)}")
    print(f"skipped, changed in last {args.min_age_minutes:g} min: {len(recent)}")

    if not args.delete:
        print("\ndry run: nothing deleted. Re-run with --delete to remove them.")
        return

    freed = 0
    for f in files:
        try:
            size = f.stat().st_size
            f.unlink()
            freed += size
        except FileNotFoundError:
            pass  # removed meanwhile, e.g. by the job's own cleanup
    print(f"\ndeleted, freed {freed / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
