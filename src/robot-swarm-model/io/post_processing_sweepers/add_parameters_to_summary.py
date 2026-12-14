"""Add the saved simulation parameters to existing summary csv files.

Every job folder of a sweep/optimization run holds a parameters_used.json
(the parameters of that run) and a summary_dataframe_job_<job>_run<uuid>.csv
(one row of scores). This script appends every parameter from the json as a
column of the summary csv, so each row contains both the parameters and the
scores of a run. The csv is overwritten in place.

Columns already present in the csv are left untouched, so scores are never
overwritten and the script can safely be run more than once.

Afterwards all summary csv files are merged into a single
results_dir/summary_all_jobs.csv (one header, one row per job).

Jobs with any file changed in the last --min-age-minutes (default 60) are left
out of both steps, so the script can run while a sweep is still writing jobs.

Usage (from the repository root):
    python src/robot-swarm-model/io/post_processing_sweepers/add_parameters_to_summary.py <results_dir> [--min-age-minutes 60]

If <results_dir> is not given, DEFAULT_RESULTS_DIR is used.
"""

import argparse
import glob
import os
import sys
import time

import pandas as pd
from tqdm.rich import tqdm

sys.path.extend(
    [
        "./src/robot-swarm-model/",
        "./src/robot-swarm-model/core/",
    ]
)

from supporting_files.utilities import load_parameters

# DEFAULT_RESULTS_DIR = (
#     "/media/alberto/T7 Shield/Alberto Doimo/optimization_results_2026_10_26"
# )
# the smb share as mounted by the file manager (GVFS, the share must be open
# in Files): Python cannot open smb:// URLs, only this local path
DEFAULT_CLOUD = (
    f"/run/user/{os.getuid()}/gvfs/"
    "smb-share:server=files.uni-konstanz.de,share=agbeleyur/Alberto/Simulations"
)
DEFAULT_RESULTS_DIR = DEFAULT_CLOUD + "/optimization_results_2026_12_7"
print(f"using default results dir: {DEFAULT_RESULTS_DIR}")


def finished_summary_files(results_dir, min_age_s=0):
    """Summary csv files of jobs where no file changed in the last min_age_s
    seconds, so jobs a running sweep is still writing are never read or touched."""
    now = time.time()
    finished = []
    for summary_file in glob.glob(results_dir + "/*/summary_dataframe_job_*.csv"):
        job_dir = os.path.dirname(summary_file)
        try:
            newest = max(e.stat().st_mtime for e in os.scandir(job_dir))
        except (FileNotFoundError, ValueError):
            continue  # removed meanwhile
        if now - newest >= min_age_s:
            finished.append(summary_file)
    return finished


def add_parameters_to_summary(results_dir, min_age_s=0):
    """Appends the parameters in parameters_used.json as columns to the
    summary_dataframe csv stored in the same job folder.

    Args:
        results_dir (string): directory containing one folder per job.
        min_age_s (float): skip jobs with files changed more recently than this.
    """
    summary_files = finished_summary_files(results_dir, min_age_s)
    missing_parameters = []
    n_updated = 0

    for summary_file in tqdm(summary_files):
        job_dir = os.path.dirname(summary_file)
        parameter_file = job_dir + "/parameters_used.json"
        if not os.path.exists(parameter_file):
            missing_parameters.append(job_dir)
            continue

        parameters_df = load_parameters(parameter_file)
        summary_df = pd.read_csv(summary_file, index_col=0)

        # only add missing columns: re-running is safe and scores are never overwritten
        missing = {
            k: v for k, v in parameters_df.items() if k not in summary_df.columns
        }
        if not missing:
            continue  # already complete: leave the file (and its mtime) alone
        for key, value in missing.items():
            summary_df[key] = value
        summary_df.to_csv(summary_file)
        n_updated += 1

    print(
        f"updated {n_updated} of {len(summary_files)} finished summary files "
        f"(the others already had all parameters)"
    )
    for job_dir in missing_parameters:
        print(f"no parameters_used.json in {job_dir}")


def merge_summary_files(results_dir, output_file=None, min_age_s=0):
    """Merges the summary_dataframe csv of every job folder into one csv,
    keeping a single header (pd.concat as in
    https://stackoverflow.com/a/30335657).

    Args:
        results_dir (string): directory containing one folder per job.
        output_file (string, optional): path of the merged csv. Defaults to
            results_dir/summary_all_jobs.csv.
        min_age_s (float): skip jobs with files changed more recently than this.

    Returns:
        DataFrame: merged summary, one row per job.
    """
    if output_file is None:
        output_file = results_dir + "/summary_all_jobs.csv"

    summary_files = glob.glob(results_dir + "/*/summary_dataframe_job_*.csv")
    if not summary_files:
        raise FileNotFoundError(
            f"no */summary_dataframe_job_*.csv found in {results_dir}"
        )
    complete_summaries = []
    incomplete_jobs = []
    for summary_file in summary_files:
        job_dir = os.path.dirname(summary_file)
        parameters_df = load_parameters(job_dir + "/parameters_used.json")
        summary_df = pd.read_csv(summary_file, index_col=0)

        # the run stops once DISTANCE_CAP is travelled: less means it did not finish
        # if summary_df["distance travelled"].iloc[0] < parameters_df["DISTANCE_CAP"]:
        if summary_df["distance travelled"].iloc[0] < 10:
            incomplete_jobs.append(job_dir)
            continue

        complete_summaries.append(summary_df)

    merged_df = pd.concat(complete_summaries, ignore_index=True)
    merged_df = merged_df.sort_values("job id", ignore_index=True)
    merged_df.to_csv(output_file, index=False)

    print(f"merged {len(complete_summaries)} summary files into {output_file}")
    for job_dir in incomplete_jobs:
        print(f"skipped, distance travelled < DISTANCE_CAP: {job_dir}")
    return merged_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results_dir", nargs="?", default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--min-age-minutes",
        type=float,
        default=30,
        help="skip jobs with files changed more recently than this (default 60)",
    )
    args = parser.parse_args()
    min_age_s = args.min_age_minutes * 60

    add_parameters_to_summary(args.results_dir, min_age_s)
    merge_summary_files(args.results_dir, min_age_s=min_age_s)
