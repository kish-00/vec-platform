"""Certified deadline-risk conformal layer (Option A bridge).

Calibrates split-conformal bounds on a scheduler's makespan prediction so an
admission test can carry a certified deadline-risk bound: admitting only DAGs
whose certified upper bound fits the deadline means every admitted DAG that
misses its deadline has ``T_real > T+``, so the marginal split-conformal
certificate ``P(T_real <= T+) >= 1 - alpha`` bounds the pooled risk. Scope
guards (Corollary 1): no admission-conditional coverage claim is made.

The marginal certificate is the split-conformal one:

    P(T_real <= T+) >= ceil((n+1)(1-alpha))/(n+1) >= 1 - alpha

over calibration + test exchangeability, where the score is the
max-normalised absolute residual  delta = |T_real - T_hat| / s(ctx)  with
per-context MAD scales floored at ``s_min`` (SACRA-PF Eq. 48-56 delay-only
variant). Because ``T+ = T_hat + s(ctx) * q`` with ``q`` the finite-sample
order statistic (Eq. 53-54), admitting only DAGs with ``T+ <= deadline`` means
every admitted miss implies a bound violation ``T_real > T+``; the marginal
certificate bounds bound violations, and admission-conditional risk is
reported as a diagnostic only.

Scope guards (mirror SACRA-PF Corollary 1): unsupported context -> reject;
infinite quantile (k > n) -> cease admission (q = +inf); no
admission-conditional coverage claim is made -- the certificate is marginal
over calibration and test randomness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

MAD_CONSTANT = 1.4826  # Eq. (48): robust sigma estimator for Gaussian residuals


@dataclass
class Record:
    """One executed DAG: prediction + realisation + context + deadline."""

    ctx: int                      # discretised context id (density bucket)
    t_hat: float                  # predicted makespan at decision time (s)
    t_real: float                 # realised makespan under fresh channel draw (s)
    deadline: float               # DAG deadline T_max (s)
    mu: float = math.inf          # MC mean makespan (Gaussian bound needs sigma)
    sigma: float = math.inf      # MC std makespan
    energy: float = math.nan     # optional realised energy (J)

    @property
    def miss(self) -> bool:
        return bool(self.t_real > self.deadline)


@dataclass
class ConformalDR:
    """Split-conformal deadline-risk calibrator (delay-only Eq. 48-56)."""

    alpha: float
    n_min: int
    s_min: float
    scales: Dict[int, Tuple[float, int]] = field(default_factory=dict)  # ctx -> (s_T, count)
    q: float = math.inf                            # Eq. (54)
    n_cal: int = 0

    # -------------------------------------------------- Eq. (48) -----------
    @classmethod
    def fit_scales(cls, records: List[Record], alpha: float, n_min: int,
                   s_min: float) -> "ConformalDR":
        by_ctx: Dict[int, List[Record]] = {}
        for r in records:
            by_ctx.setdefault(r.ctx, []).append(r)
        scales: Dict[int, Tuple[float, int]] = {}
        for ctx, recs in by_ctx.items():
            r = np.array([rec.t_real - rec.t_hat for rec in recs])
            mad = float(np.median(np.abs(r - np.median(r))))
            s = max(MAD_CONSTANT * mad, s_min)
            scales[ctx] = (s, len(recs))
        return cls(alpha=alpha, n_min=n_min, s_min=s_min, scales=scales)

    # ---------------------------------------------- Eq. (49)-(52) delay-only
    def score(self, rec: Record) -> float:
        if rec.ctx not in self.scales:
            return math.inf
        sT = self.scales[rec.ctx][0]
        return abs(rec.t_real - rec.t_hat) / sT

    @staticmethod
    def min_records_for_quantile(alpha: float) -> int:
        """Smallest calibration-pool size n for which the Eq. (53) order
        statistic exists: k = ceil((n+1)(1-alpha)) <= n  <=>  n >= (1-alpha)/alpha."""
        return math.ceil((1.0 - alpha) / alpha)

    def fit_quantile(self, cal_records: List[Record]) -> float:
        scores = []
        for r in cal_records:
            if not self.context_supported(r.ctx):
                raise ValueError(
                    f"calibration record ctx={r.ctx} unsupported "
                    f"(n_min={self.n_min}); calibrate supported contexts only")
            s = self.score(r)
            if math.isfinite(s):
                scores.append(s)
        scores.sort()
        n = len(scores)
        self.n_cal = n
        if n == 0:
            self.q = math.inf
            return self.q
        k = math.ceil((n + 1) * (1.0 - self.alpha))     # Eq. (53)
        if k > n:                                       # Eq. (54) cease guard
            self.q = math.inf
        else:
            self.q = scores[k - 1]
        return self.q

    # -------------------------------------------------- fit_split ----------
    @classmethod
    def fit_split(cls, records: List[Record], alpha: float, n_min: int,
                  s_min: float, scale_frac: float = 0.6) -> "ConformalDR":
        """Fit scales on one calibration sub-pool and the quantile on a
        disjoint one.

        Scale estimation and order-statistic selection use separate records so
        calibration scores stay exchangeable with test scores, mirroring
        SACRA-PF's pilot/validation split (sacra/select/calibration.py). The
        test set is left entirely untouched. If the quantile sub-pool is too
        small for the order statistic, Eq. (54) yields q = +inf (cease
        admission), handled by ``fit_quantile``.
        """
        n_scale = max(1, int(round(len(records) * scale_frac)))
        scale_cal = records[:n_scale]
        quant_cal = records[n_scale:]
        inst = cls.fit_scales(scale_cal, alpha=alpha, n_min=n_min, s_min=s_min)
        inst.fit_quantile(quant_cal)
        return inst

    # -------------------------------------------------- Eq. (55) -----------
    def bound(self, ctx: int, t_hat: float) -> Tuple[float, bool]:
        """Certified upper bound T+; finite only when ctx supported and q finite."""
        entry = self.scales.get(ctx)
        if (entry is None or entry[1] < self.n_min
                or not math.isfinite(self.q)):
            return math.inf, False
        sT = entry[0]
        return t_hat + sT * self.q, True

    def context_supported(self, ctx: int) -> bool:
        entry = self.scales.get(ctx)
        return entry is not None and entry[1] >= self.n_min

    # -------------------------------------------------- Eq. (56) -----------
    def admit(self, ctx: int, t_hat: float, deadline: float) -> Tuple[bool, dict]:
        """Admit iff certified bound fits the deadline. Returns (admitted, info)."""
        info: dict = {"ctx": ctx,
                      "supported": self.context_supported(ctx),
                      "q_finite": math.isfinite(self.q)}
        if not self.context_supported(ctx):
            info["reason"] = "unsupported_context"
            return False, info
        if not math.isfinite(self.q):
            info["reason"] = "infinite_quantile"
            return False, info
        t_up, ok = self.bound(ctx, t_hat)
        info["t_bound"] = t_up
        if t_up <= deadline:
            info["reason"] = "admitted"
            return True, info
        info["reason"] = "deadline_bound"
        return False, info


@dataclass
class GaussianDR:
    """Gaussian chance-constraint comparator (CP-RBD Eq. 29): mu + beta*sigma."""

    beta: float = 1.645  # 95% one-sided Gaussian quantile

    def bound(self, mu: float, sigma: float) -> float:
        return mu + self.beta * sigma

    def admit(self, mu: float, sigma: float, deadline: float) -> Tuple[bool, dict]:
        t_up = self.bound(mu, sigma)
        if t_up <= deadline:
            return True, {"reason": "admitted", "t_bound": t_up}
        return False, {"reason": "deadline_bound", "t_bound": t_up}


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def empirical_miss_rate(records: List[Record],
                        bounds: Optional[List[Tuple[float, bool]]] = None
                        ) -> Dict[str, float]:
    """Empirical deadline-miss fraction over records.

    When ``bounds`` (per-record (T+, admitted) pairs, e.g. from
    ``ConformalDR.admit`` info) is given, also reports, among ADMITTED DAGs
    only: coverage of the certified bound and the miss rate. These are
    admission-conditional diagnostics -- Corollary 1 scope: no
    admission-conditional coverage claim is certified; the certificate is
    marginal over calibration+test exchangeability for the fixed rule.
    ``miss_rate_raw`` covers every test record regardless of admission.
    """
    n = len(records)
    misses = sum(1 for r in records if r.miss)
    out: Dict[str, float] = {
        "n": float(n),
        "miss_rate_raw": misses / n if n else 0.0,
    }
    if bounds is not None:
        claimed = [(r, b) for r, b in zip(records, bounds) if b[1]]
        cov_hits = sum(1 for r, b in claimed if r.t_real <= b[0])
        out["n_admitted"] = float(len(claimed))
        out["coverage_admitted"] = ((cov_hits / len(claimed))
                                    if claimed else float("nan"))
        out["miss_rate_admitted"] = ((sum(1 for r, b in claimed if r.miss)
                                      / len(claimed)) if claimed else float("nan"))
    return out


__all__ = ["Record", "ConformalDR", "GaussianDR", "empirical_miss_rate",
           "MAD_CONSTANT"]
