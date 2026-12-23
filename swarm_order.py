"""
Order parameters and state classification for 2D collective motion.

Implements the scores from the slides:
    PO   Percolation Order          largest connected component / N
    GO   Global Order               polarization of all headings
    LN   Local Nematic order        axis alignment among k nearest neighbours
    GpO  Group Order                size-weighted polarization of clusters
    Pi   Rotational Order           signed angular momentum about the centre of mass
    Pi_n Unsigned Rotational Order  unsigned angular momentum (detects double mills)
    kappa(d)                        distance-dependent perception concentration

and the decision tree
    PO low  -> GpO high -> Local Flocking, else Disorder
    PO high -> GO high  -> Flocking
            -> Pi_n high -> Pi high -> Milling, else Double Milling
            -> LN high   -> Rotating Chains, else Swarming

Conventions
    x : (N, 2) array of positions
    h : (N, 2) array of headings (normalised internally), or
    alpha : (N,) array of heading angles in radians (h = (cos a, sin a))

Positions are treated as open space by default. Pass `box=L` (scalar or
(Lx, Ly)) to use periodic boundaries for the proximity graph and the
nearest-neighbour search. The rotational orders need a well-defined centre of
mass, so they always use open-space coordinates.

Requires numpy and scipy.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional, Sequence, Union

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ArrayLike = Union[np.ndarray, Sequence]
Box = Optional[Union[float, Sequence[float]]]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _as_positions(x: ArrayLike) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(f"positions must have shape (N, 2), got {x.shape}")
    return x


def headings_from_angles(alpha: ArrayLike) -> np.ndarray:
    """Unit heading vectors h = (cos a, sin a) from angles in radians."""
    alpha = np.asarray(alpha, dtype=float)
    return np.column_stack([np.cos(alpha), np.sin(alpha)])


def _as_unit_headings(h: ArrayLike) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    if h.ndim == 1:                      # angles given
        return headings_from_angles(h)
    if h.ndim != 2 or h.shape[1] != 2:
        raise ValueError(f"headings must have shape (N, 2) or (N,), got {h.shape}")
    norm = np.linalg.norm(h, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("zero-length heading vector")
    return h / norm


def _tree(x: np.ndarray, box: Box) -> cKDTree:
    if box is None:
        return cKDTree(x)
    box = np.broadcast_to(np.asarray(box, dtype=float), (2,))
    return cKDTree(np.mod(x, box), boxsize=box)


# --------------------------------------------------------------------------
# proximity graph and clusters
# --------------------------------------------------------------------------

def proximity_clusters(x: ArrayLike, r_coh: float, box: Box = None) -> np.ndarray:
    """Cluster label of each agent in the proximity graph G(t).

    Agents i and j share an edge if ||x_i - x_j|| < r_coh; clusters are the
    connected components of that graph.
    """
    x = _as_positions(x)
    n = len(x)
    pairs = _tree(x, box).query_pairs(r_coh, output_type="ndarray")
    # query_pairs uses <= r; drop pairs exactly at r_coh to match the strict "<"
    if len(pairs):
        d = x[pairs[:, 0]] - x[pairs[:, 1]]
        if box is not None:
            b = np.broadcast_to(np.asarray(box, dtype=float), (2,))
            d -= b * np.round(d / b)
        pairs = pairs[np.einsum("ij,ij->i", d, d) < r_coh ** 2]
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])) if len(pairs)
                     else (np.zeros(0), (np.zeros(0, int), np.zeros(0, int))),
                     shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    return labels


# --------------------------------------------------------------------------
# order parameters
# --------------------------------------------------------------------------

def percolation_order(x: ArrayLike, r_coh: float, box: Box = None,
                      labels: Optional[np.ndarray] = None) -> float:
    """PO = N_c,max / N, in [1/N, 1]."""
    x = _as_positions(x)
    if labels is None:
        labels = proximity_clusters(x, r_coh, box)
    return np.bincount(labels).max() / len(x)


def global_order(h: ArrayLike) -> float:
    """GO = || (1/N) sum_q h_q ||, in [0, 1]."""
    h = _as_unit_headings(h)
    return float(np.linalg.norm(h.mean(axis=0)))


def local_nematic_order(x: ArrayLike, h: ArrayLike, k: int = 6,
                        box: Box = None) -> float:
    """LN = (1/N) sum_q | (1/(k+1)) sum_{p in {q} u N_k(q)} exp(2 i alpha_p) |.

    N_k(q) are the k nearest neighbours of q (by position). The doubled angle
    makes opposite headings count as aligned, so LN measures shared axes.
    """
    x = _as_positions(x)
    h = _as_unit_headings(h)
    n = len(x)
    k = min(k, n - 1)
    # query k+1 points: the first is q itself (distance 0)
    _, idx = _tree(x, box).query(x if box is None else np.mod(x, np.broadcast_to(box, (2,))),
                                 k=k + 1)
    idx = np.atleast_2d(idx)
    alpha = np.arctan2(h[:, 1], h[:, 0])
    z = np.exp(2j * alpha)[idx]          # (N, k+1)
    return float(np.abs(z.mean(axis=1)).mean())


def group_order(x: ArrayLike, h: ArrayLike, r_coh: float, n_min: int = 5,
                box: Box = None, labels: Optional[np.ndarray] = None) -> float:
    """GpO = (1/N) sum_{k: N_c,k >= N_min} N_c,k || (1/N_c,k) sum_{q in C_k} h_q ||.

    Equivalent to (1/N) sum over large-enough clusters of || sum_{q in C_k} h_q ||.
    """
    x = _as_positions(x)
    h = _as_unit_headings(h)
    if labels is None:
        labels = proximity_clusters(x, r_coh, box)
    sizes = np.bincount(labels)
    # summed heading per cluster
    hx = np.bincount(labels, weights=h[:, 0], minlength=len(sizes))
    hy = np.bincount(labels, weights=h[:, 1], minlength=len(sizes))
    keep = sizes >= n_min
    return float(np.hypot(hx[keep], hy[keep]).sum() / len(x))


def _radial_unit_vectors(x: np.ndarray) -> np.ndarray:
    r = x - x.mean(axis=0)
    norm = np.linalg.norm(r, axis=1, keepdims=True)
    norm[norm == 0] = 1.0                # an agent exactly at the centre contributes 0
    return r / norm


def _cross2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def rotational_order(x: ArrayLike, h: ArrayLike) -> float:
    """Pi = (1/N) | sum_q r_hat_q ^ h_q |  (signed rotations cancel)."""
    x = _as_positions(x)
    h = _as_unit_headings(h)
    return float(abs(_cross2d(_radial_unit_vectors(x), h).mean()))


def unsigned_rotational_order(x: ArrayLike, h: ArrayLike) -> float:
    """Pi_n = (1/N) sum_q | r_hat_q ^ h_q |  (counter-rotations do not cancel)."""
    x = _as_positions(x)
    h = _as_unit_headings(h)
    return float(np.abs(_cross2d(_radial_unit_vectors(x), h)).mean())


# --------------------------------------------------------------------------
# perception noise kappa(d)
# --------------------------------------------------------------------------

def kappa(d: ArrayLike, rho_c: float, kappa_min: float = 10.0) -> np.ndarray:
    """kappa(d) = max{ pi / (2 zeta(d)^2) - 1/(2 pi), kappa_min }.

    zeta(d) = arcsin(min(1, rho_c / d)) is taken as the half-angle that a
    neighbour of radius rho_c subtends at distance d. This is a reconstruction
    from the slide (it reproduces kappa = 3/(2 pi) for d <= rho_c and the
    plotted curve); check it against the original source before relying on it.
    """
    d = np.asarray(d, dtype=float)
    with np.errstate(divide="ignore"):
        ratio = np.where(d > 0, rho_c / d, np.inf)
    zeta = np.arcsin(np.minimum(1.0, ratio))
    k = np.pi / (2.0 * zeta ** 2) - 1.0 / (2.0 * np.pi)
    return np.maximum(k, kappa_min)


# --------------------------------------------------------------------------
# all scores + decision tree
# --------------------------------------------------------------------------

@dataclass
class Scores:
    PO: float
    GO: float
    LN: float
    GpO: float
    Pi: float
    Pi_n: float

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Thresholds:
    """Cut-offs for 'high'. These defaults are placeholders, not the slides'
    values (the slides give none): tune them for your model and N.

    Mind the baselines for random, uncorrelated headings (see
    `random_baselines`): GO and Pi ~ 1/sqrt(N), LN ~ 1/sqrt(k+1) roughly,
    and Pi_n ~ 2/pi ~ 0.64, because E|sin(theta)| = 2/pi. A Pi_n cut-off
    must therefore sit well above 0.64."""
    PO: float = 0.5
    GO: float = 0.5
    LN: float = 0.5
    GpO: float = 0.5
    Pi: float = 0.5
    Pi_n: float = 0.85


def random_baselines(x: ArrayLike, r_coh: float, k: int = 6, n_min: int = 5,
                     box: Box = None, n_rep: int = 200, seed: int = 0) -> dict:
    """Mean and std of each score when the headings at positions x are
    replaced by independent uniform random angles. Useful for setting
    thresholds: 'high' should be clearly above these values."""
    rng = np.random.default_rng(seed)
    x = _as_positions(x)
    rows = [compute_scores(x, 2 * np.pi * rng.random(len(x)), r_coh, k, n_min, box).as_dict()
            for _ in range(n_rep)]
    return {key: (float(np.mean([r[key] for r in rows])),
                  float(np.std([r[key] for r in rows]))) for key in rows[0]}


def compute_scores(x: ArrayLike, h: ArrayLike, r_coh: float, k: int = 6,
                   n_min: int = 5, box: Box = None) -> Scores:
    """All six scores for one snapshot."""
    x = _as_positions(x)
    h = _as_unit_headings(h)
    labels = proximity_clusters(x, r_coh, box)
    return Scores(
        PO=percolation_order(x, r_coh, labels=labels),
        GO=global_order(h),
        LN=local_nematic_order(x, h, k=k, box=box),
        GpO=group_order(x, h, r_coh, n_min=n_min, labels=labels),
        Pi=rotational_order(x, h),
        Pi_n=unsigned_rotational_order(x, h),
    )


def classify(s: Scores, t: Thresholds = Thresholds()) -> str:
    """Extended decision tree from the slides."""
    if s.PO < t.PO:
        return "Local Flocking" if s.GpO >= t.GpO else "Disorder"
    if s.GO >= t.GO:
        return "Flocking"
    if s.Pi_n >= t.Pi_n:
        return "Milling" if s.Pi >= t.Pi else "Double Milling"
    return "Rotating Chains" if s.LN >= t.LN else "Swarming"


def scores_over_time(X: ArrayLike, H: ArrayLike, r_coh: float, k: int = 6,
                     n_min: int = 5, box: Box = None, burn_in: int = 0) -> Scores:
    """Time-averaged scores for a trajectory X, H of shape (T, N, 2)
    (H may also be angles of shape (T, N)). Frames before `burn_in` are skipped."""
    X = np.asarray(X, dtype=float)
    H = np.asarray(H, dtype=float)
    rows = [compute_scores(X[t], H[t], r_coh, k=k, n_min=n_min, box=box).as_dict()
            for t in range(burn_in, len(X))]
    return Scores(**{key: float(np.mean([r[key] for r in rows])) for key in rows[0]})


# --------------------------------------------------------------------------
# demo
# --------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, r_coh = 200, 1.5

    def blob(n, centre=(0.0, 0.0), radius=4.0):
        r = radius * np.sqrt(rng.random(n))
        a = 2 * np.pi * rng.random(n)
        return np.column_stack([r * np.cos(a), r * np.sin(a)]) + centre

    def ring(n, radius=8.0, width=0.5):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.01 * rng.standard_normal(n)
        r = radius + width * rng.standard_normal(n)
        return np.column_stack([r * np.cos(a), r * np.sin(a)]), a

    def noisy(alpha, sd=0.15):
        return alpha + sd * rng.standard_normal(alpha.shape)

    cases = {}

    # Flocking: one blob, common heading
    cases["flock"] = (blob(N), noisy(np.full(N, 0.3)))

    # Milling: ring, all counter-clockwise (tangent = angle + pi/2)
    xr, a = ring(N)
    cases["mill"] = (xr, noisy(a + np.pi / 2))

    # Double milling: ring, half clockwise, half counter-clockwise
    xr, a = ring(N)
    sign = np.where(rng.random(N) < 0.5, 1.0, -1.0)
    cases["double mill"] = (xr, noisy(a + sign * np.pi / 2))

    # Rotating chain: agents along a line, moving both ways along its axis
    t = np.linspace(-15, 15, N)
    xc = np.column_stack([t, 0.2 * rng.standard_normal(N)])
    cases["chain"] = (xc, noisy(np.where(rng.random(N) < 0.5, 0.0, np.pi)))

    # Swarming: one blob, random headings
    cases["swarm"] = (blob(N), 2 * np.pi * rng.random(N))

    # Local flocking: four separated blobs, each with its own heading
    xs, hs = [], []
    for c, a0 in zip([(-30, -30), (30, -30), (-30, 30), (30, 30)], [0.0, 1.6, 3.1, 4.7]):
        xs.append(blob(N // 4, c)); hs.append(noisy(np.full(N // 4, a0)))
    cases["local flocks"] = (np.vstack(xs), np.concatenate(hs))

    # Disorder: sparse gas, random headings
    cases["disorder"] = (100 * rng.random((N, 2)), 2 * np.pi * rng.random(N))

    print(f"{'case':<14}" + "".join(f"{k:>7}" for k in ["PO", "GO", "LN", "GpO", "Pi", "Pi_n"])
          + "   state")
    for name, (x, alpha) in cases.items():
        s = compute_scores(x, alpha, r_coh=r_coh, k=6, n_min=5)
        print(f"{name:<14}" + "".join(f"{v:7.2f}" for v in s.as_dict().values())
              + f"   {classify(s)}")

    print("\nrandom-heading baselines on the swarm positions (mean, sd):")
    for key, (m, sd) in random_baselines(cases["swarm"][0], r_coh, n_rep=100).items():
        print(f"  {key:<5} {m:.2f} +- {sd:.2f}")

    print("\nkappa(d) for rho_c = 1:",
          dict(zip([0.5, 1, 2, 3, 5], np.round(kappa([0.5, 1, 2, 3, 5], 1.0, kappa_min=0), 2))))
