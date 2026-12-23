import sys
import unittest
from unittest import mock

import numpy as np

sys.path.extend(
    [
        "./src/robot-swarm-model/",
        "./src/robot-swarm-model/core/",
        "./src/robot-swarm-model/plot/",
    ]
)
from scores import order_scores
from scores.milling_score import compute_milling


class TestClusterScores(unittest.TestCase):
    # radius 1: a chain of 3 (its ends are 1.8 apart), a pair and a lone bat
    positions = [[[0, 0], [0.9, 0], [1.8, 0], [5, 5], [5.5, 5], [9, 9]]]
    # chain aligned, pair opposite
    directions = [[[1, 0], [1, 0], [1, 0], [0, 1], [0, -1], [1, 0]]]

    def test_hand_computed_frame(self):
        percolation, cluster_size, group_order = order_scores.compute_cluster_scores(
            self.positions, self.directions, 1
        )
        self.assertAlmostEqual(percolation[0], 3 / 6)
        self.assertAlmostEqual(cluster_size[0], (3**2 + 2**2 + 1**2) / 6)
        # chain 3 * 1, pair 2 * 0, the lone bat is below MIN_CLUSTER_SIZE
        self.assertAlmostEqual(group_order[0], 3 / 6)

    def test_distance_equal_to_the_radius_is_no_link(self):
        percolation, _, _ = order_scores.compute_cluster_scores(
            [[[0, 0], [1, 0]]], [[[1, 0], [1, 0]]], 1
        )
        self.assertAlmostEqual(percolation[0], 1 / 2)

    def test_blocks_give_the_same_as_single_frames(self):
        rng = np.random.default_rng(0)
        positions = 3 * rng.random((50, 6, 2))
        directions = rng.normal(size=(50, 6, 2))
        with mock.patch.object(order_scores, "PAIRS_PER_BLOCK", 7 * 6**2):
            blocks = order_scores.compute_cluster_scores(positions, directions, 1)
        for frame in range(50):
            single = order_scores.compute_cluster_scores(
                positions[[frame]], directions[[frame]], 1
            )
            np.testing.assert_allclose([s[frame] for s in blocks], np.ravel(single))


class TestUnsignedRotationalOrder(unittest.TestCase):
    def test_double_mill(self):
        # ring with every second bat going the other way round
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        positions = np.column_stack([np.cos(angles), np.sin(angles)])
        directions = np.column_stack([-np.sin(angles), np.cos(angles)])
        directions[::2] *= -1
        unsigned = order_scores.compute_unsigned_rotational_order(
            [positions], [directions]
        )
        self.assertAlmostEqual(unsigned[0], 1)
        self.assertAlmostEqual(compute_milling(directions, positions), 0)

    def test_bat_at_the_centre_counts_as_zero(self):
        unsigned = order_scores.compute_unsigned_rotational_order(
            [[[-1, 0], [0, 0], [1, 0]]], [[[0, 1], [0, 1], [0, 1]]]
        )
        self.assertAlmostEqual(unsigned[0], 2 / 3)


class TestAttractionRange(unittest.TestCase):
    def test_level_at_the_range_is_the_threshold(self):
        for absorption in (0, 1):
            distance = order_scores.attraction_range(
                {
                    "EMITTED_SPL": 99,
                    "SPL_THRESHOLD_FOR_ATTRACTION": 93,
                    "AIR_ABSORPTION": absorption,
                }
            )
            level = 99 - 20 * np.log10(distance) - absorption * distance
            self.assertAlmostEqual(level, 93)


class TestSummarizeAfterStart(unittest.TestCase):
    def test_first_20_s_are_left_out(self):
        # 0.5 s per frame: 40 frames of start phase, then two more
        summary = order_scores.summarize_after_start({"score": [5] * 40 + [1, 3]}, 0.5)
        self.assertEqual(
            summary, {"mean score, after 20 s": 2, "std score, after 20 s": 1}
        )


if __name__ == "__main__":
    unittest.main()
