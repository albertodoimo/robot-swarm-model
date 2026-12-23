"""Add the scores of scores/order_scores.py (percolation order, weighted cluster
size, group order, unsigned rotational order) to a finished sweep, and the
polarization and milling averaged over the same part of the run.

For every row of the merged summary csv it reads the stored history of the job,
results_dir/data_file_storage/history_job_number_<job id>.pkl.gz, and computes
the same columns as the scoring of a new run. The histories and the summary csv
are only read, never changed. Written next to the summary csv:
    <summary>_order_scores.csv          the summary with the new columns
    <summary>_order_scores_per_job.csv  the new columns of the jobs scored so far

The second file grows after every job: if the script is stopped or the share
disconnects, start it again and it only reads the jobs still missing.

The new columns stay NaN if the history of a job is missing, damaged or of
another run: job ids start at 0 in every sweep, so the mean polarization of the
history has to be the one in the summary row.

Usage (from the repository root, with the share open in Files):
    python src/robot-swarm-model/io/post_processing_sweepers/add_order_scores.py [results_dir] [summary_csv] [--where QUERY]

--where scores only the rows matching a pandas query, for example the jobs of
the heatmaps in plot_pareto_from_csv.py:
    --where "SPL_THRESHOLD_FOR_ATTRACTION == 99 and SPL_THRESHOLD_FOR_REPULSION == 102"
"""

import argparse
import gzip
import os
import pickle
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.extend(
    [
        "./src/robot-swarm-model/",
        "./src/robot-swarm-model/core/",
    ]
)

from scores.order_scores import order_timeseries, summarize_after_start
from scores.run_all_score_calculations import filter_bat_positions_from_history

# the share as mounted by the file manager, as in recover_local_polarization.py
DEFAULT_RESULTS_DIR = (
    f"/run/user/{os.getuid()}/gvfs/"
    "smb-share:server=files.uni-konstanz.de,share=agbeleyur/Alberto/Simulations"
    "/optimization_results_2026_12_7"
)
DEFAULT_SUMMARY_FILE = (
    "./optimization_results_2026_12_7/summary_all_jobs_local_pol_recovered.csv"
)
# fixed cluster radii (m), as in run_simulation_for_optima.py
DISTANCES = np.arange(0.5, 2, 0.5)
# histories held in memory at once: up to about 3 GB each (100,000 frames)
N_WORKERS = 4


def score_job(row, results_dir):
    """New summary columns of one job, from its history. Returns
    (scores or None if skipped, message or None)."""
    history_file = (
        f"{results_dir}/data_file_storage/history_job_number_{row['job id']}.pkl.gz"
    )
    try:
        with gzip.open(history_file, "rb") as f:
            history = pickle.load(f)
    except (OSError, EOFError, zlib.error, pickle.UnpicklingError) as error:
        return None, f"history not read ({type(error).__name__}): {history_file}"

    # stored in every frame by the simulation
    timeseries = {
        "polarization": [frame["polarization_score"] for frame in history],
        "milling": [frame["milling_score"] for frame in history],
    }
    if not np.isclose(np.mean(timeseries["polarization"]), row["mean polarization"]):
        return None, f"history of another run than the summary row: {history_file}"

    positions, directions = filter_bat_positions_from_history(history)
    timeseries |= order_timeseries(positions, directions, row, DISTANCES)
    scores = summarize_after_start(timeseries, row["TIME_STEP"])
    return {"job id": row["job id"], **scores}, None


def add_order_scores(results_dir, summary_file, where=None):
    if not os.path.isdir(results_dir + "/data_file_storage"):
        raise FileNotFoundError(
            f"no data_file_storage in {results_dir} (is the share open in Files?)"
        )
    per_job_file = summary_file.replace(".csv", "_order_scores_per_job.csv")
    output_file = summary_file.replace(".csv", "_order_scores.csv")

    summary_df = pd.read_csv(summary_file)
    to_score = summary_df.query(where) if where else summary_df
    if os.path.exists(per_job_file):
        scored = pd.read_csv(per_job_file)["job id"]
        to_score = to_score[~to_score["job id"].isin(scored)]
    print(f"{len(to_score)} jobs to score")

    messages = []
    with ProcessPoolExecutor(N_WORKERS) as pool:
        results = pool.map(score_job, to_score.to_dict("records"), repeat(results_dir))
        for scores, message in tqdm(results, total=len(to_score)):
            if scores is None:
                messages.append(message)
                continue
            # saved after every job, so a stopped run can continue
            pd.DataFrame([scores]).to_csv(
                per_job_file,
                mode="a",
                header=not os.path.exists(per_job_file),
                index=False,
            )
    for message in messages:
        print(message)

    scores_df = pd.read_csv(per_job_file)
    merged_df = summary_df.merge(
        scores_df, on="job id", how="left", validate="one_to_one"
    )
    merged_df.to_csv(output_file, index=False)
    print(f"{len(scores_df)} of {len(summary_df)} jobs scored, written to {output_file}")
    return merged_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results_dir", nargs="?", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("summary_csv", nargs="?", default=DEFAULT_SUMMARY_FILE)
    parser.add_argument("--where", help="score only the rows matching this pandas query")
    args = parser.parse_args()
    add_order_scores(args.results_dir, args.summary_csv, args.where)
