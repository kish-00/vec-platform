"""Shared metric definitions for the VEC Research Platform.

Pure NumPy, no heavy ML dependencies. All functions are stateless and return
``MetricResult`` dataclasses carrying the value plus provenance (method,
scenario, cell, seed) so cross-package comparisons are reproducible.

Metric catalog
--------------
Primary objectives (CP-RBD / SACRA-PF):
    J_E  Energy          total compute + transmit energy (J)
    J_D  Delay           DAG / task makespan (s)
    J_B  Load imbalance  variance of per-MEC utilisation
    J_R  Deadline risk   fraction of DAGs missing their deadline

SACRA-PF admission / coverage:
    R_adm    Admission rate   fraction of offered DAGs admitted
    R_service Service rate   fraction of admitted DAGs meeting deadlines
    Coverage   Joint coverage pooled simultaneous coverage over cells

VFC:
    global_delay      average task completion delay (s)
    queue_congestion  time-averaged queue length (tasks)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float
    method: str
    scenario: str
    cell: str
    seed: int
    extras: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "value": self.value,
            "method": self.method,
            "scenario": self.scenario,
            "cell": self.cell,
            "seed": self.seed,
            **{f"extra_{k}": v for k, v in self.extras.items()},
        }


# ---------------------------------------------------------------------------
# Primary objectives
# ---------------------------------------------------------------------------
def energy(total_compute_j: float, total_transmit_j: float,
           method: str, scenario: str, cell: str, seed: int,
           extras: Optional[Dict[str, float]] = None) -> MetricResult:
    """J_E: total compute + transmit energy in Joules."""
    value = float(total_compute_j + total_transmit_j)
    return MetricResult("J_E", value, method, scenario, cell, seed,
                        extras=extras or {})


def delay(makespan_s: float, method: str, scenario: str, cell: str, seed: int,
          extras: Optional[Dict[str, float]] = None) -> MetricResult:
    """J_D: makespan in seconds."""
    return MetricResult("J_D", float(makespan_s), method, scenario, cell,
                        seed, extras=extras or {})


def load_imbalance(utilisation: List[float], method: str, scenario: str,
                   cell: str, seed: int,
                   extras: Optional[Dict[str, float]] = None) -> MetricResult:
    """J_B: variance of per-MEC-server utilisation."""
    arr = np.asarray(utilisation, dtype=float)
    if arr.size == 0:
        value = 0.0
    else:
        value = float(np.var(arr))
    return MetricResult("J_B", value, method, scenario, cell, seed,
                        extras=extras or {})


def deadline_risk(violations: int, total: int, method: str, scenario: str,
                  cell: str, seed: int,
                  extras: Optional[Dict[str, float]] = None) -> MetricResult:
    """J_R: empirical fraction of DAGs missing their deadline."""
    if total <= 0:
        value = 0.0
    else:
        value = float(violations) / float(total)
    return MetricResult("J_R", value, method, scenario, cell, seed,
                        extras=extras or {})


# ---------------------------------------------------------------------------
# SACRA-PF admission / coverage
# ---------------------------------------------------------------------------
def admission_rate(admitted: int, offered: int, method: str, scenario: str,
                   cell: str, seed: int,
                   extras: Optional[Dict[str, float]] = None) -> MetricResult:
    """R_adm: fraction of offered DAGs admitted."""
    if offered <= 0:
        value = 0.0
    else:
        value = float(admitted) / float(offered)
    return MetricResult("R_adm", value, method, scenario, cell, seed,
                        extras=extras or {})


def service_rate(served: int, admitted: int, method: str, scenario: str,
                 cell: str, seed: int,
                 extras: Optional[Dict[str, float]] = None) -> MetricResult:
    """R_service: fraction of admitted DAGs meeting deadlines."""
    if admitted <= 0:
        value = 0.0
    else:
        value = float(served) / float(admitted)
    return MetricResult("R_service", value, method, scenario, cell, seed,
                        extras=extras or {})


def joint_coverage(coverages: List[float], method: str, scenario: str,
                   cell: str, seed: int,
                   extras: Optional[Dict[str, float]] = None) -> MetricResult:
    """Coverage: mean of per-cell coverage fractions.

    This averages the coverage fraction reported per cell, so cells with few
    admitted DAGs weigh the same as cells with many. It is NOT pooled
    simultaneous coverage -- use ``joint_coverage_pooled`` for the headline
    Coverage number (target >= 0.975), which matches SACRA-PF's
    ``coverage_pooled`` convention (sum covered / sum total over cells).
    """
    arr = np.asarray(coverages, dtype=float)
    value = float(arr.mean()) if arr.size else 0.0
    return MetricResult("Coverage", value, method, scenario, cell, seed,
                        extras=extras or {})


def joint_coverage_pooled(cell_results: List[Tuple[int, int]],
                          method: str, scenario: str, cell: str, seed: int,
                          extras: Optional[Dict[str, float]] = None
                          ) -> MetricResult:
    """Coverage: pooled simultaneous coverage over admitted cells.

    ``cell_results`` is a list of per-cell ``(covered_count, total_count)``
    pairs; cells with ``total_count == 0`` (nothing admitted) are excluded.
    Value = sum(covered) / sum(total) across cells -- the headline Coverage
    convention (target >= 0.975), matching SACRA-PF's ``coverage_pooled``.
    Returns NaN when every cell is empty.
    """
    tot_k = 0
    tot_n = 0
    for covered, total in cell_results:
        if total:
            tot_k += int(covered)
            tot_n += int(total)
    value = tot_k / tot_n if tot_n else float("nan")
    e = dict(extras or {})
    e["coverage_k"] = float(tot_k)
    e["coverage_n"] = float(tot_n)
    return MetricResult("Coverage", value, method, scenario, cell, seed,
                        extras=e)


# ---------------------------------------------------------------------------
# VFC
# ---------------------------------------------------------------------------
def global_delay(avg_delay_s: float, method: str, scenario: str, cell: str,
                 seed: int,
                 extras: Optional[Dict[str, float]] = None) -> MetricResult:
    """VFC global delay: average task completion delay in seconds."""
    return MetricResult("global_delay", float(avg_delay_s), method, scenario,
                        cell, seed, extras=extras or {})


def queue_congestion(avg_queue: float, method: str, scenario: str, cell: str,
                     seed: int,
                     extras: Optional[Dict[str, float]] = None) -> MetricResult:
    """VFC queue congestion: time-averaged queue length in tasks."""
    return MetricResult("queue_congestion", float(avg_queue), method,
                        scenario, cell, seed, extras=extras or {})


# ---------------------------------------------------------------------------
# Convenience: weighted scalar objective for CP-RBD local search
# ---------------------------------------------------------------------------
def cp_rbd_scalar(energy_j: float, delay_s: float, load_var: float,
                  deadline_risk_frac: float,
                  w_energy: float = 1.0, w_delay: float = 1.0,
                  w_load: float = 1.0, w_risk: float = 5.0) -> float:
    """Scalarised CP-RBD objective (used by local-search optimizer).

    scalar = w_E*J_E + w_D*J_D + w_B*J_B + w_R*J_R
    """
    return (w_energy * energy_j + w_delay * delay_s
            + w_load * load_var + w_risk * deadline_risk_frac)


__all__ = [
    "MetricResult",
    "energy",
    "delay",
    "load_imbalance",
    "deadline_risk",
    "admission_rate",
    "service_rate",
    "joint_coverage",
    "joint_coverage_pooled",
    "global_delay",
    "queue_congestion",
    "cp_rbd_scalar",
]
