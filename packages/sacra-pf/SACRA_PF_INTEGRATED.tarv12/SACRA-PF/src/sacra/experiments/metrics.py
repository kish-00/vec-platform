"""Experiment metrics (paper §VII protocol).

Definitions used consistently across all methods:
  arrivals        : total workflows offered in the measured episodes
  admitted        : workflows whose admission test passed (executed or
                    attempt-executed; realised replay failures count as
                    admitted-but-failed)
  R_adm           : admitted / arrivals
  hits            : executed with realised delay <= absolute deadline
  R_succ          : hits / arrivals          (end-to-end success ratio)
  R_service       : hits / admitted          (service ratio among admitted;
                    NaN when nothing was admitted -- conditional metric,
                    excluded from aggregation, like coverage)
  R_miss          : 1 - R_service            (deadline miss ratio, admitted;
                    NaN when nothing was admitted)
  coverage        : joint coverage among executed WITH calibrated bounds
                    (Wilson 95% CI); -1 sentinel -> not reported
  mean_delay      : mean realised end-to-end delay over executed [s]
  mean_energy     : mean realised vehicle-accounted energy over executed [J]
  decide_ms       : mean per-arrival decision wall time [ms]
  calibrate_s     : calibration stage wall time [s]
  replay_fail     : realised replays that became infeasible under fading
"""
import math
import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.959963985) -> tuple:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def cell_metrics(records, n_arrivals: int, n_replay_fail: int,
                 decide_ms: float, calibrate_s: float = 0.0) -> dict:
    recs = list(records)
    admitted = len(recs) + n_replay_fail
    hits = sum(1 for r in recs if r.t_real <= r.deadline)
    cov_flags = [r.covered for r in recs]
    cov_n = sum(1 for c in cov_flags if c >= 0)
    cov_k = sum(1 for c in cov_flags if c == 1)
    out = {
        "arrivals": int(n_arrivals),
        "admitted": int(admitted),
        "R_adm": admitted / max(n_arrivals, 1),
        "hits": int(hits),
        "R_succ": hits / max(n_arrivals, 1),
        # service metrics are CONDITIONAL on admission: a cell that admitted
        # nothing has no service observation (NaN, excluded from means) and
        # must not be scored 0.0 -- that would conflate "no admissions" with
        # "every admission missed its deadline"
        "R_service": hits / admitted if admitted else float("nan"),
        "R_miss": 1.0 - hits / admitted if admitted else float("nan"),
        "mean_delay": float(np.mean([r.t_real for r in recs])) if recs else float("nan"),
        "mean_energy": float(np.mean([r.e_real for r in recs])) if recs else float("nan"),
        "coverage": cov_k / cov_n if cov_n else float("nan"),
        "coverage_k": int(cov_k), "coverage_n": int(cov_n),
        "decide_ms": float(decide_ms),
        "calibrate_s": float(calibrate_s),
        "replay_fail": int(n_replay_fail),
    }
    if cov_n:
        lo, hi = wilson_ci(cov_k, cov_n)
        out["coverage_ci"] = [lo, hi]
    return out


def aggregate_reps(per_rep: list) -> dict:
    """Mean +- 95% CI across stochastic repetitions for scalar metrics."""
    keys = ["R_adm", "R_succ", "R_service", "R_miss", "mean_delay",
            "mean_energy", "decide_ms", "coverage", "calibrate_s",
            "w_star", "q_final", "n_pilot", "n_val"]
    out = {"n_reps": len(per_rep)}
    # backward-compatible guard: checkpoints written before the NaN
    # convention store R_service/R_miss = 0.0 for zero-admission reps;
    # mask them here so re-aggregation matches cell_metrics' semantics
    zero_adm = np.array([r.get("admitted", 0) == 0 for r in per_rep])
    for k in keys:
        vals = np.array([r.get(k, float("nan")) for r in per_rep], dtype=float)
        if k in ("R_service", "R_miss"):
            vals = vals[~zero_adm]
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            out[k] = float("nan")
            out[k + "_ci"] = [float("nan"), float("nan")]
            continue
        m = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        out[k] = m
        out[k + "_ci"] = [m - 1.96 * se, m + 1.96 * se]
    # pooled coverage with Wilson CI (all admitted records across reps)
    K = sum(r["coverage_k"] for r in per_rep)
    N = sum(r["coverage_n"] for r in per_rep)
    if N:
        lo, hi = wilson_ci(K, N)
        out["coverage_pooled"] = K / N
        out["coverage_pooled_ci"] = [lo, hi]
    out["arrivals_total"] = int(sum(r["arrivals"] for r in per_rep))
    out["admitted_total"] = int(sum(r["admitted"] for r in per_rep))
    # realised replay failures among measured arrivals (count, summed over
    # reps) -- populated for every method so the accounting is auditable
    out["replay_fail"] = int(sum(int(r.get("replay_fail", 0))
                                 for r in per_rep))
    return out
