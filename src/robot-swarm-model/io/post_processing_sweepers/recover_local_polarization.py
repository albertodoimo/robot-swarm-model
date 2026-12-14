"""Recover the local polarization scores of a finished sweep from the
timeseries csv of every job, and write a corrected merged summary csv.

Before the fix in scores/run_all_score_calculations.py, every frame of the
timeseries columns "local polarization, range X" holds the pair
(score, local density) that compute_local_polarization returns, and the
summary columns "mean / std local polarization, range X" are the mean / std
of both numbers together, so they are wrong. The score is the first number
of each pair: this script takes it from every frame and recomputes the mean
and std over all frames, as the scoring does (np.mean, np.std). Frames that
already hold a plain score (jobs scored after the fix) are used as they are.

The job folders are only read, never changed. The merged summary (one row
per job: every summary column and parameter, local polarization replaced)
is written to output_csv. Like merge_summary_files in
add_parameters_to_summary.py, jobs that travelled less than 10 m are left
out. Jobs without a timeseries csv keep their row with the local
polarization set to NaN, so no wrong value survives.

Reading thousands of timeseries csv files through the GVFS mount of the smb
share is very slow (about 0.15 MB/s measured): copy the job folders to a
local disk first (rsync) and pass that folder as results_dir.

Usage (from the repository root):
    python src/robot-swarm-model/io/post_processing_sweepers/recover_local_polarization.py [results_dir] [output_csv]
"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

DEFAULT_RESULTS_DIR = (
    f"/run/user/{os.getuid()}/gvfs/"
    "smb-share:server=files.uni-konstanz.de,share=agbeleyur/Alberto/Simulations"
    "/optimization_results_2026_12_7"
)
# written next to the local copy of the old merged summary
DEFAULT_OUTPUT_FILE = (
    "./optimization_results_2026_12_7/summary_all_jobs_local_pol_recovered.csv"
)
# job folders read at the same time
N_WORKERS = 8
TIMESERIES_PREFIX = "local polarization, range "
# first number of a "(np.float64(score), np.float64(density))" or
# "(score, density)" cell
FIRST_NUMBER = r"^\(\s*(?:np\.float64\()?\s*([^,()\s]+)"


def frame_scores(column):
    """Local polarization score of every frame of one timeseries column:
    the first number of each (score, density) pair, or the value itself if
    the column already holds plain scores."""
    if pd.api.types.is_numeric_dtype(column):
        return column.to_numpy(dtype=float)
    first = column.astype(str).str.extract(FIRST_NUMBER, expand=False)
    return pd.to_numeric(first, errors="coerce").to_numpy(dtype=float)


def recover_job(summary_file):
    """Summary row of one job with the local polarization recomputed from
    its timeseries csv. Returns (row or None if skipped, message or None)."""
    summary_df = pd.read_csv(summary_file, index_col=0)
    # the run stops once DISTANCE_CAP is travelled: less means it did not
    # finish (same threshold as merge_summary_files)
    if summary_df["distance travelled"].iloc[0] < 10:
        return None, f"skipped, distance travelled < 10: {summary_file}"

    timeseries_file = summary_file.replace(
        "summary_dataframe_job_", "timeseries_dataframe_job_"
    )
    local_columns = [c for c in summary_df.columns if "local polarization" in c]
    if not os.path.exists(timeseries_file):
        summary_df[local_columns] = np.nan
        return summary_df, f"no timeseries csv, local polarization NaN: {summary_file}"

    timeseries_df = pd.read_csv(
        timeseries_file, usecols=lambda c: c.startswith(TIMESERIES_PREFIX)
    )
    message = None
    for column in timeseries_df.columns:
        scores = frame_scores(timeseries_df[column])
        unread = np.isnan(scores).sum() - timeseries_df[column].isna().sum()
        if unread > 0:
            message = f"{unread} frames not read in {column}: {timeseries_file}"
        summary_df[f"mean {column}"] = np.mean(scores)
        summary_df[f"std {column}"] = np.std(scores)
    return summary_df, message


def recover_local_polarization(results_dir, output_file):
    summary_files = glob.glob(results_dir + "/*/summary_dataframe_job_*.csv")
    if not summary_files:
        raise FileNotFoundError(
            f"no */summary_dataframe_job_*.csv found in {results_dir}"
        )

    rows = []
    messages = []
    with ProcessPoolExecutor(N_WORKERS) as pool:
        results = pool.map(recover_job, summary_files, chunksize=4)
        for row, message in tqdm(results, total=len(summary_files)):
            if row is not None:
                rows.append(row)
            if message is not None:
                messages.append(message)

    merged_df = pd.concat(rows, ignore_index=True)
    merged_df = merged_df.sort_values("job id", ignore_index=True)
    merged_df.to_csv(output_file, index=False)

    for message in messages:
        print(message)
    print(f"recovered {len(rows)} of {len(summary_files)} jobs into {output_file}")
    return merged_df


if __name__ == "__main__":
    results_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RESULTS_DIR
    output_file = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT_FILE
    print(f"results dir: {results_dir}")
    recover_local_polarization(results_dir, output_file)
