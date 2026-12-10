import random
import sys
import uuid
import os
from pathlib import Path
from typing import Tuple

import hydra
import matplotlib.pyplot as plt
import numpy as np
import optuna
import omegaconf
from omegaconf import DictConfig
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("div", lambda a, b: float(a) / float(b), replace=True)
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from tqdm import tqdm

sys.path.extend(
    [
        "./src/robot-swarm-model/",
        "./src/robot-swarm-model/core/",
        "./src/robot-swarm-model/plot/",
    ]
)

from data_storage.combine_files_post_storage import (
    stitch_together_pickle_history_lists_and_store,
)

from scores.collision_scores import compute_collision_counts_and_length
from scores.milling_score import compute_milling
from scores.polarization_score import compute_polarization
from scores.local_polarization_score import compute_local_polarization
from scores.run_all_score_calculations import (
    filter_bat_positions_from_history,
    reformat_history,
)
from plotting.visualizer import visualize
from scores.run_all_score_calculations import given_history_list_generate_score_files
from simulation.class_simulation import Simulation
from supporting_files.utilities import load_parameters
from numpy.lib.stride_tricks import sliding_window_view


@hydra.main(
    version_base=None, config_path="../core/config/", config_name="optimization_config"
)
def run_simulation_w_score_calcs(cfg: DictConfig) -> float:
    random.seed(cfg.arena.seed)
    np.random.seed(cfg.arena.seed)

    hydra_job_dir = HydraConfig.get().runtime.output_dir
    hydra_parent_dir = str(Path(hydra_job_dir).parent)
    job_uuid = uuid.uuid4()

    # fail safe for storage
    try:
        hydra_job_num = getattr(HydraConfig.get().job, "num", uuid.uuid4())
    except omegaconf.errors.MissingMandatoryValue:
        hydra_job_num = job_uuid

    OUTPUT_DIR = hydra_job_dir
    # print(OUTPUT_DIR)
    print(cfg)
    # print(hydra_parent_dir)

    sim = Simulation(
        cfg,
        OUTPUT_DIR,
        store_history=True,
        store_data_for_plotting=True,
        termination_criteria="distance",  # time or distance
        store_plot_only_fields=False,  # scoring never reads them; saves ~70% RAM
    )
    sim.run()

    history_list = stitch_together_pickle_history_lists_and_store(
        OUTPUT_DIR,
        hydra_parent_dir + "/data_file_storage/",
        f"job_number_{hydra_job_num}",
    )

    # also returns the inter-bat collision count, computed from this same history
    _, bat_bat_collision, _ = given_history_list_generate_score_files(
        history_list,
        hydra_job_dir,
        job_uuid,
        hydra_job_num,
        range_of_distance_for_local_score=np.arange(0.5, 2, 0.5),
    )

    # history_list is already loaded and time-sorted above; reading the pickles
    # a second time doubled peak memory and got long runs OOM-killed
    bat_positions_raw = history_list
    # the run stops once the slowest robot travels DISTANCE_CAP: less means it crashed
    distance_covered = np.min(history_list[-1]["bat_distance_covered"])
    transient_frames = int(20 / cfg.arena.TIME_STEP)
    if (
        distance_covered < cfg.arena.DISTANCE_CAP
        or len(bat_positions_raw) <= transient_frames
    ):
        return np.inf

    # polarization and local polarization (0.5, 1 and 1.5 m) of every frame are in
    # the timeseries csv written by given_history_list_generate_score_files above
    # pol_time_series = [
    #     compute_polarization(bat_direction_frame)
    #     for bat_direction_frame in bat_directions
    # ]
    # milling_time_series = [
    #     compute_milling(bat_direction_frame, bat_positions[i])
    #     for i, bat_direction_frame in enumerate(bat_directions)
    # ]

    # compute_local_polarization returns (score, local_density); keep the score
    # local_polarization_list = [
    #     compute_local_polarization(
    #         bat_directions_frame,
    #         bat_positions[i],
    #         parameters_df,
    #         1,
    #         "mean",
    #     )[0]
    #     for i, bat_directions_frame in enumerate(bat_directions)
    # ]

    # skip the first 30 s of simulated time (one history frame per TIME_STEP)
    # local_polarization_steady = local_polarization_list[transient_frames:]

    # mean_pol_of_group = np.mean(pol_time_series[transient_frames:])
    # mena_milling_of_group = np.mean(milling_time_series)
    # print(total_collision_rate, max_pol_of_group, mena_milling_of_group)

    # print(
    #     bat_bat_collision / cfg.arena.SIM_DURATION, running_median_local_polarization[0]
    # )
    # return (
    #     bat_bat_collision / cfg.arena.SIM_DURATION,
    #     running_median_local_polarization[0],
    # )

    collision_score = bat_bat_collision
    # print(collision_score, local_polarization_steady)

    for filepath in os.listdir(hydra_job_dir):
        if ".pkl" in filepath:
            os.remove(hydra_job_dir + "/" + filepath)
        elif "_initial.pkl" in filepath:
            os.remove(hydra_job_dir + "/" + filepath)

    return collision_score


if __name__ == "__main__":
    run_simulation_w_score_calcs()
