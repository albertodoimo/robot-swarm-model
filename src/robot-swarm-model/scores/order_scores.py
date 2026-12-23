"""Cluster and rotation scores, computed for all frames of a run at once.

In every frame two bats are linked if they are closer than a radius; clusters
are the connected components of these links. With N bats in clusters of size N_k:

    percolation order           PO   = max(N_k) / N          (1/N to 1)
    weighted mean cluster size  S_w  = sum(N_k^2) / N        (1 to N bats)
    group order                 GpO  = sum(N_k * P_k) / N    (0 to 1)
    unsigned rotational order   Pi_n = mean(|r x h|)         (0 to 1)

P_k is the polarization of cluster k (0 below MIN_CLUSTER_SIZE bats), h the
heading of a bat and r the unit vector to it from the centre of all bats.
Random headings give Pi_n = 2/pi = 0.64, not 0. The global order GO and the
rotational order Pi are compute_polarization and compute_milling.

Same formulas in the literature: PO, Kyriakopoulos et al. 2019 (largest cluster);
S_w, Saberi 2015, eq. 3; GpO, Miyahara et al. 2025, eq. 3.10. Pi_n follows M_abs
of Chuang et al. 2007, eq. 10, but counts all bats equally.
"""

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.special import lambertw

from scores.unit_vectors import normalize_rows

# seconds left out of the summary: the bats spawn close together, so every run
# starts as one cluster (same as transient_frames in run_simulation_for_optima.py)
START_PHASE = 20
# smallest cluster that counts in the group order (N_min)
MIN_CLUSTER_SIZE = 2
# pairwise distances held in memory at once (5000 frames of 20 bats)
PAIRS_PER_BLOCK = 2_000_000


def attraction_range(parameters_df):
    """Distance (m) at which a call has dropped to SPL_THRESHOLD_FOR_ATTRACTION,
    straight ahead of the caller (shorter elsewhere if calls are directional)."""
    # spl = EMITTED_SPL - 20 * log10(r) - AIR_ABSORPTION * r (class_sounds.py)
    range_without_absorption = 10 ** (
        (parameters_df["EMITTED_SPL"] - parameters_df["SPL_THRESHOLD_FOR_ATTRACTION"])
        / 20
    )
    absorption = parameters_df["AIR_ABSORPTION"] * np.log(10) / 20
    if absorption == 0:
        return range_without_absorption
    # solves r * exp(absorption * r) = range_without_absorption
    return lambertw(absorption * range_without_absorption).real / absorption


def compute_cluster_scores(bat_positions, bat_directions, radius):
    """Percolation order, weighted mean cluster size and group order per frame.

    Args:
        bat_positions (array): frames x bats x 2
        bat_directions (array): frames x bats x 2
        radius (float): bats closer than this (m) are linked

    Returns:
        tuple: the three scores, each an array with one value per frame
    """
    positions = np.asarray(bat_positions, dtype=float)
    headings = normalize_rows(bat_directions).reshape(positions.shape)
    n_frames, n_bats, _ = positions.shape
    percolation, cluster_size, group_order = np.empty((3, n_frames))

    frames_per_block = max(1, PAIRS_PER_BLOCK // n_bats**2)
    for start in range(0, n_frames, frames_per_block):
        block = slice(start, start + frames_per_block)
        difference = positions[block, :, None] - positions[block, None]
        linked = np.einsum("tijk,tijk->tij", difference, difference) < radius**2
        frame, i, j = np.nonzero(np.triu(linked, 1))
        # one graph for the block: bat i of frame t is node t * n_bats + i. Links
        # never join two frames, so every cluster lies within one frame
        n_nodes = len(linked) * n_bats
        graph = coo_array(
            (np.ones(len(frame)), (frame * n_bats + i, frame * n_bats + j)),
            shape=(n_nodes, n_nodes),
        )
        _, labels = connected_components(graph, directed=False)

        sizes = np.bincount(labels)
        summed_x = np.bincount(labels, headings[block, :, 0].ravel())
        summed_y = np.bincount(labels, headings[block, :, 1].ravel())
        polarization = np.hypot(summed_x, summed_y) / sizes
        polarization[sizes < MIN_CLUSTER_SIZE] = 0

        # sum(N_k * value_k) / N is the mean over bats of their own cluster's value
        size_per_bat = sizes[labels].reshape(-1, n_bats)
        percolation[block] = size_per_bat.max(axis=1) / n_bats
        cluster_size[block] = size_per_bat.mean(axis=1)
        group_order[block] = polarization[labels].reshape(-1, n_bats).mean(axis=1)
    return percolation, cluster_size, group_order


def compute_unsigned_rotational_order(bat_positions, bat_directions):
    """Like milling, but turning left and right do not cancel: one value per
    frame, from arrays of frames x bats x 2."""
    positions = np.asarray(bat_positions, dtype=float)
    headings = normalize_rows(bat_directions).reshape(positions.shape)
    from_centre = positions - positions.mean(axis=1, keepdims=True)
    distance = np.linalg.norm(from_centre, axis=2)
    cross = np.abs(
        from_centre[..., 0] * headings[..., 1] - from_centre[..., 1] * headings[..., 0]
    )
    # a bat exactly at the centre counts as 0
    per_bat = np.divide(cross, distance, out=np.zeros_like(cross), where=distance > 0)
    return per_bat.mean(axis=1)


def order_timeseries(bat_positions, bat_directions, parameters_df, distances):
    """All scores of this module as {column name: one value per frame}; the
    cluster scores for every distance (m) and for the attraction range."""
    # converted here once, not again for every radius
    positions = np.asarray(bat_positions, dtype=float)
    directions = np.asarray(bat_directions, dtype=float)
    radii = {f"range {distance}": distance for distance in distances}
    radii["attraction range"] = attraction_range(parameters_df)

    timeseries = {
        "unsigned rotational order": compute_unsigned_rotational_order(
            positions, directions
        )
    }
    names = ["percolation order", "weighted cluster size", "group order"]
    for label, radius in radii.items():
        scores = compute_cluster_scores(positions, directions, radius)
        for name, values in zip(names, scores):
            timeseries[f"{name}, {label}"] = values
    return timeseries


def summarize_after_start(timeseries, time_step):
    """Mean and std over time of every timeseries without the first START_PHASE
    seconds, as {"mean <name>, after 20 s": ...}. NaN if the run is shorter."""
    first_frame = int(START_PHASE / time_step)
    summary = {}
    for name, values in timeseries.items():
        values = values[first_frame:]
        summary[f"mean {name}, after {START_PHASE} s"] = np.mean(values)
        summary[f"std {name}, after {START_PHASE} s"] = np.std(values)
    return summary
