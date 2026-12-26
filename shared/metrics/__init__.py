"""Shared metrics for the VEC Research Platform.

Canonical metric definitions used across ``cp-rbd``, ``sacra-pf``, and
``vfc-offloading-rl`` so results are comparable. Pure NumPy; no heavy ML
dependencies.
"""

from .metrics import (
    MetricResult,
    admission_rate,
    cp_rbd_scalar,
    delay,
    deadline_risk,
    energy,
    global_delay,
    joint_coverage,
    joint_coverage_pooled,
    load_imbalance,
    queue_congestion,
    service_rate,
)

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

__version__ = "1.0.0"
