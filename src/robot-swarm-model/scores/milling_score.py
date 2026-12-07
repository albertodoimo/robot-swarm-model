import numpy as np

from scores.unit_vectors import normalize_rows


def compute_milling(bat_directions, bat_positions):
    """Compute milling score of aa give frame of bat positions and directions
    Maagnitude of the sum of cross products between normalized direction vector
    of all the agents and the vector to the group centroid from the agents position.

    Args:
        bat_directions (list): list of Vectors of bat directions
        bat_positions (list): list of Vectors of bat positions

    Returns:
        int: milling score, ranges from 0-1
    """
    if len(bat_positions) == 0:
        return np.nan
    position_frame = bat_positions  # [i]
    normalized_vectors = normalize_rows(bat_directions)

    group_centriod = np.mean(position_frame, axis=0)

    difference_vector_from_mean = (
        np.asarray(position_frame, dtype=float) - group_centriod
    )
    normalized_difference_from_mean = normalize_rows(difference_vector_from_mean)

    # 2D cross product (z component), same arithmetic as np.cross: a0*b1 - a1*b0
    cross_product_with_direction = (
        normalized_difference_from_mean[:, 0] * normalized_vectors[:, 1]
        - normalized_difference_from_mean[:, 1] * normalized_vectors[:, 0]
    )

    mean_cross_vector = np.mean(cross_product_with_direction, axis=0)

    magnitude_of_mean_cross_vector = np.linalg.norm(mean_cross_vector)
    return magnitude_of_mean_cross_vector
