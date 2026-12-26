"""Certified deadline-risk conformal layer (Option A).

Pure-NumPy split-conformal calibration of scheduler makespan predictions with
per-context MAD scales, finite-sample quantile with cease-admission guard, and
a deadline-risk admission test. Delay-only variant of SACRA-PF Eq. 48-56 plus
the Gaussian chance-constraint comparator (CP-RBD Eq. 29).

Importable from any package when the repository root is on ``sys.path``.
"""
from .core import (ConformalDR, GaussianDR, Record, empirical_miss_rate,
                   MAD_CONSTANT)

__all__ = ["ConformalDR", "GaussianDR", "Record", "empirical_miss_rate",
           "MAD_CONSTANT"]
