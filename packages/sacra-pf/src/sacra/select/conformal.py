"""Joint split-conformal calibration for delay and energy (paper §V).

Equation/code map (all documented instantiations of the client's spec):
  Eq.(48)  pilot-derived positive per-context scales s_T(x), s_E(x):
           1.4826 * MAD of pilot residuals, floored at s_min > 0.
  Eq.(49)  per-dimension normalised residuals  delta_T = |T - T_hat| / s_T(x)
  Eq.(50)                                     delta_E = |E - E_hat| / s_E(x)
  Eq.(51)  scalar nonconformity score  delta = max(delta_T, delta_E)
  Eq.(52)  score computed on calibration pool only (pilot/test never used).
  Eq.(53)  split-conformal order statistic  k = ceil((n+1)(1-alpha))
  Eq.(54)  quantile q = k-th smallest calibration score; k > n  =>  q = +inf
           (cease admission guard; Theorem 1 scope).
  Eq.(55)  simultaneous calibrated bounds
           T+ = T_hat + s_T(x) q,   E+ = E_hat + s_E(x) q.
  Eq.(56)  admission test: context supported (n >= n_min), q finite,
           T+ <= D, E+ <= B_usable(v).

Theorem 1 (marginal joint coverage >= 1 - alpha) follows from exchangeability
of calibration scores with the test score under the single max-score (51):
P(delta_test <= q) >= ceil((n+1)(1-alpha))/(n+1) >= 1 - alpha.
Corollary 1 scope guards implemented here: no admission-conditional coverage
claim, infinite-quantile cease, unsupported-context rejection.
"""
from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class Record:
    """One executed workflow with prediction + realisation + context."""
    ctx: int          # discretised context (density bucket)
    t_hat: float
    e_hat: float
    t_real: float
    e_real: float
    deadline: float
    t_bound: float = math.inf     # calibrated upper bound (Eq. 55), if any
    e_bound: float = math.inf

    @property
    def covered(self) -> int:
        """Joint coverage indicator (realised within simultaneous bounds)."""
        if not math.isfinite(self.t_bound) or not math.isfinite(self.e_bound):
            return -1                       # no calibrated claim (baselines)
        return int(self.t_real <= self.t_bound and self.e_real <= self.e_bound)


@dataclass
class ConformalModel:
    alpha: float
    n_min: int
    s_min_time: float
    s_min_energy: float
    scales: dict = field(default_factory=dict)     # ctx -> (s_T, s_E)  Eq.(48)
    q: float = math.inf                            # Eq.(54)
    n_cal: int = 0
    ctx_counts: dict = field(default_factory=dict)  # pilot support per context

    # -------------------------------------------------- Eq. (48) ------------
    @classmethod
    def fit_scales(cls, pilot_records, alpha, n_min, s_min_t, s_min_e) -> "ConformalModel":
        by_ctx = {}
        for r in pilot_records:
            by_ctx.setdefault(r.ctx, []).append(r)
        scales, counts = {}, {}
        for ctx, recs in by_ctx.items():
            rT = np.array([r.t_real - r.t_hat for r in recs])
            rE = np.array([r.e_real - r.e_hat for r in recs])
            sT = max(1.4826 * float(np.median(np.abs(rT - np.median(rT)))),
                     s_min_t)
            sE = max(1.4826 * float(np.median(np.abs(rE - np.median(rE)))),
                     s_min_e)
            scales[ctx] = (sT, sE)
            counts[ctx] = len(recs)
        return cls(alpha=alpha, n_min=n_min, s_min_time=s_min_t,
                   s_min_energy=s_min_e, scales=scales, ctx_counts=counts)

    # ---------------------------------------------- Eq. (49)-(52) -----------
    def score(self, rec: Record) -> float:
        if rec.ctx not in self.scales:
            return math.inf
        sT, sE = self.scales[rec.ctx]
        dT = abs(rec.t_real - rec.t_hat) / sT
        dE = abs(rec.e_real - rec.e_hat) / sE
        return max(dT, dE)

    # -------------------------------------------------- Eq. (53)-(54) -------
    @staticmethod
    def min_records_for_quantile(alpha: float) -> int:
        """Smallest calibration-pool size n for which the Eq. (53) order
        statistic exists: k = ceil((n+1)(1-alpha)) <= n  <=>  n >= (1-alpha)/alpha.
        Below this, Eq. (54) correctly yields an infinite (cease) quantile."""
        return math.ceil((1.0 - alpha) / alpha)

    def fit_quantile(self, cal_records) -> float:
        scores = sorted(self.score(r) for r in cal_records)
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
    def fit_split(cls, pilot_records, alpha, n_min, s_min_t, s_min_e,
                  scale_frac: float = 0.6) -> "ConformalModel":
        """Fit scales on one calibration sub-pool and the quantile on a
        disjoint one, mirroring the pilot/validation split in
        sacra/select/calibration.py so calibration scores stay exchangeable
        with test scores. The test set is left entirely untouched."""
        n_scale = max(1, int(round(len(pilot_records) * scale_frac)))
        scale_cal = pilot_records[:n_scale]
        quant_cal = pilot_records[n_scale:]
        inst = cls.fit_scales(scale_cal, alpha, n_min, s_min_t, s_min_e)
        inst.fit_quantile(quant_cal)
        return inst

    # -------------------------------------------------- Eq. (55) ------------
    def bounds(self, ctx: int, t_hat: float, e_hat: float):
        if ctx not in self.scales or not math.isfinite(self.q):
            return math.inf, math.inf
        sT, sE = self.scales[ctx]
        return t_hat + sT * self.q, e_hat + sE * self.q

    def context_supported(self, ctx: int) -> bool:
        return self.ctx_counts.get(ctx, 0) >= self.n_min

    # -------------------------------------------------- Eq. (56) ------------
    def admit(self, ctx: int, t_hat: float, e_hat: float, deadline: float,
              battery_left: float):
        """Returns (admitted: bool, info: dict). Implements Eq.(56) + guards."""
        info = {"ctx": ctx, "supported": self.context_supported(ctx),
                "q_finite": math.isfinite(self.q)}
        if not self.context_supported(ctx):
            info["reason"] = "unsupported_context"
            return False, info
        if not math.isfinite(self.q):
            info["reason"] = "infinite_quantile"
            return False, info
        t_up, e_up = self.bounds(ctx, t_hat, e_hat)
        info.update({"t_bound": t_up, "e_bound": e_up})
        if not (t_up <= deadline):
            info["reason"] = "deadline_bound"
            return False, info
        if not (e_up <= battery_left):
            info["reason"] = "battery_bound"
            return False, info
        info["reason"] = "admitted"
        return True, info
