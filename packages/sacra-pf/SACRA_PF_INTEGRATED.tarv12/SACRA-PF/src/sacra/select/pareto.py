"""Multi-objective selection: Pareto front + augmented Tchebycheff (Eq. 44-45).

Eq.(44)  Pareto non-dominated set over the two objectives (delay, energy),
         both minimised.
Eq.(45)  augmented weighted Tchebycheff scalarisation on the non-dominated set:
             min_x  max_l  w_l (f_l(x) - z_l*) / s_l
                    + rho_aug * sum_l w_l (f_l(x) - z_l*) / s_l
         with objectives scaled by their range over the candidate set
         (documented instantiation), reference point z* = per-objective min,
         and a FROZEN deterministic tie-break (value, then candidate index)
         so repeated selections are reproducible.
"""
import numpy as np


def non_dominated(points) -> list:
    """Indices of non-dominated points (both objectives minimised). Eq. (44)."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    idxs = []
    for i in range(n):
        xi, yi = pts[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            xj, yj = pts[j]
            if xj <= xi and yj <= yi and (xj < xi or yj < yi):
                dominated = True
                break
            if xj == xi and yj == yi and j < i:   # duplicate: keep first
                dominated = True
                break
        if not dominated:
            idxs.append(i)
    return idxs


def _tchebycheff_scores(points, idxs, w_delay, w_energy, rho_aug=1e-3):
    """Augmented weighted Tchebycheff scores over the front subset. Eq. (45).

    Returns (order_in_idxs, aug_values) with the frozen lexicographic
    tie-break (aug_value, sum_objectives, index) -- deterministic.
    """
    pts = np.asarray(points, dtype=float)
    sub = pts[idxs]
    z_star = sub.min(axis=0)                       # ideal point on the front
    rng = sub.max(axis=0) - z_star                 # per-objective scale
    rng = np.where(rng > 0, rng, 1.0)
    w = np.array([w_delay, w_energy], dtype=float)
    w = w / w.sum()
    norm = (sub - z_star) / rng                    # (k, 2) normalised regrets
    wnorm = norm * w                               # Eq. (45): weighted regrets
    aug = wnorm.max(axis=1) + rho_aug * wnorm.sum(axis=1)
    order = sorted(range(len(idxs)),
                   key=lambda k: (round(float(aug[k]), 12),
                                  round(float(norm[k].sum()), 12),
                                  idxs[k]))
    return order, aug


def tchebycheff_order(points, idxs, w_delay, w_energy, rho_aug=1e-3):
    """Full preference order of the front subset under Eq. (45).

    Returns ALL candidate indices (in `points` coordinates), most-preferred
    first.  Used by the admission ladder in Algorithm 1: the conformal /
    nominal admission test is applied to candidates in this order and the
    first admissible route is selected.
    """
    order, _ = _tchebycheff_scores(points, idxs, w_delay, w_energy, rho_aug)
    return [idxs[k] for k in order]


def tchebycheff_pick(points, idxs, w_delay, w_energy, rho_aug=1e-3):
    """Augmented weighted Tchebycheff over the front subset. Eq. (45).

    Returns (best_idx_in_points, aug_value). Tie-break frozen lexicographic:
    (aug_value, sum_objectives, index) -- deterministic across runs.
    """
    order, aug = _tchebycheff_scores(points, idxs, w_delay, w_energy, rho_aug)
    k = order[0]
    return idxs[k], float(aug[k])
