"""Unit vectors for the score functions."""

import numpy as np


def normalize_rows(vectors):
    """Divide each 2D vector by its length; returns an (N, 2) float array.

    Same values, bit for bit, as [v / np.linalg.norm(v) for v in vectors]:
    np.linalg.norm(v) is sqrt(v.dot(v)), and np.vecdot runs that same dot loop
    (cblas_ddot) once per row, so one call replaces N norm calls.
    """
    rows = np.asarray(vectors, dtype=float).reshape(-1, 2)
    return rows / np.sqrt(np.vecdot(rows, rows))[:, None]
