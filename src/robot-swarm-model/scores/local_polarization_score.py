# implementation from jitesh jawar + guttal et al 2019 noise induced schooling in fishes.
# breif exaplination
# take the unit direction vectors of all the agents and sum them up.
# score is the length of the resultant vector
import math

import numpy as np
import scipy as scp

from scores.unit_vectors import normalize_rows


def compute_local_polarization(
    bat_directions,
    bat_positions,
    parameters_df,
    neighbourhood_distance_threshold,
    type_id,
):
    """compute the polarization of a frame of bat directions.
    Magnitude of the sum of the normalized direction vector of all the agents.

    Args:
        bat_directions (list): List containing Vectors of bat directions

    Returns:
        int: polarization score, ranges from 0 to 1
    """
    normalized_vectors = normalize_rows(bat_directions).tolist()
    pair_wise_distance_matrix = scp.spatial.distance_matrix(
        bat_positions, bat_positions
    )
    scores_for_neighbourhood_per_bat = []
    neighbourhood_area = math.pi * (neighbourhood_distance_threshold**2)
    local_density_list = []
    bats_with_neighbours = []
    mean_direction_of_neighbourhoods = []
    for i, distances_from_bat_i in enumerate(pair_wise_distance_matrix.tolist()):
        # sum bat i first, then its neighbours in index order: np.mean(axis=0) over
        # these rows adds them in exactly this order, so the mean is bit-identical
        number_of_bats_within_neighbourhood = 1
        summed_x, summed_y = normalized_vectors[i]
        for j, distance_to_bat_j in enumerate(distances_from_bat_i):
            if i != j:
                if distance_to_bat_j < neighbourhood_distance_threshold:
                    number_of_bats_within_neighbourhood += 1
                    summed_x += normalized_vectors[j][0]
                    summed_y += normalized_vectors[j][1]
        _local_density = (number_of_bats_within_neighbourhood - 1) / neighbourhood_area
        local_density_list.append(_local_density)

        if number_of_bats_within_neighbourhood <= 1:
            scores_for_neighbourhood_per_bat.append(0)
            continue

        # magnitude filled in below, for all neighbourhoods at once
        scores_for_neighbourhood_per_bat.append(None)
        bats_with_neighbours.append(i)
        mean_direction_of_neighbourhoods.append(
            (
                summed_x / number_of_bats_within_neighbourhood,
                summed_y / number_of_bats_within_neighbourhood,
            )
        )

    if bats_with_neighbours:
        # same as np.linalg.norm of each mean vector (see normalize_rows)
        mean_directions = np.array(mean_direction_of_neighbourhoods)
        magnitudes = np.sqrt(np.vecdot(mean_directions, mean_directions))
        for i, magnitude_of_summed_vector_for_neighbourhood in zip(
            bats_with_neighbours, magnitudes
        ):
            scores_for_neighbourhood_per_bat[i] = (
                magnitude_of_summed_vector_for_neighbourhood
            )

    if type_id == "mean":
        local_polarization_score_for_group = np.mean(scores_for_neighbourhood_per_bat)
        local_density = np.mean(local_density_list)
    elif type_id == "median":
        local_polarization_score_for_group = np.median(scores_for_neighbourhood_per_bat)
        local_density = np.median(local_density_list)
    elif type_id == "max":
        local_polarization_score_for_group = np.max(scores_for_neighbourhood_per_bat)
        local_density = local_density_list[np.argmax(scores_for_neighbourhood_per_bat)]
    elif (
        isinstance(type_id, int)
        and type_id >= 0
        and type_id <= len(scores_for_neighbourhood_per_bat)
    ):
        local_polarization_score_for_group = scores_for_neighbourhood_per_bat[type_id]
        local_density = local_density_list[type_id]
    else:
        raise TypeError("Input is not valid (not mean or the bat id!)")

    return local_polarization_score_for_group, local_density


if __name__ == "__main__":
    x = [(0, 1), (1, 0)]
