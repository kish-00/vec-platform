"""Unit tests for shared/conformal: certified deadline-risk bounds."""
from __future__ import annotations

import math

import numpy as np
import pytest

from shared.conformal import ConformalDR, GaussianDR, Record, empirical_miss_rate


def _recs(ctx, t_hat, t_real, deadline, mu=math.inf, sigma=math.inf):
    return [Record(ctx=ctx, t_hat=th, t_real=tr, deadline=d, mu=mu, sigma=sigma)
            for th, tr, d in zip(t_hat, t_real, deadline)]


def test_quantile_exact_order_statistic():
    cal = ConformalDR.fit_scales([], alpha=0.1, n_min=1, s_min=1e-6)
    cal.scales = {0: (1.0, 100)}
    # scores 1..20 sorted; k = ceil(21*0.9) = 19 -> q = 19th smallest = 19
    recs = _recs(0, [0.0] * 20, list(range(1, 21)), [99.0] * 20)
    q = cal.fit_quantile(recs)
    assert q == pytest.approx(19.0)
    assert cal.n_cal == 20


def test_min_records_boundary():
    # k = ceil((n+1)(1-alpha)) <= n first holds at n >= ceil((1-alpha)/alpha)
    assert ConformalDR.min_records_for_quantile(0.05) == 19
    cal = ConformalDR.fit_scales([], alpha=0.05, n_min=1, s_min=1e-6)
    cal.scales = {0: (1.0, 50)}
    recs = _recs(0, [0.0] * 18, list(range(1, 19)), [99.0] * 18)
    q = cal.fit_quantile(recs)          # n=18 -> k=19 > n -> cease
    assert q == math.inf
    recs19 = _recs(0, [0.0] * 19, list(range(1, 20)), [99.0] * 19)
    q19 = cal.fit_quantile(recs19)      # n=19 -> k=19 <= n
    assert q19 == pytest.approx(19.0)


def test_scales_mad_floor():
    # residuals with known MAD; floor kicks in when MAD tiny
    recs = _recs(7, [10.0] * 6, [10.0, 10.1, 9.9, 10.05, 9.95, 10.0],
                 [99.0] * 6)
    cal = ConformalDR.fit_scales(recs, alpha=0.1, n_min=1, s_min=0.5)
    s, cnt = cal.scales[7]
    assert cnt == 6
    assert s == pytest.approx(0.5)     # floored
    cal2 = ConformalDR.fit_scales(recs, alpha=0.1, n_min=1, s_min=1e-9)
    r = np.array([r.t_real - r.t_hat for r in recs])
    mad = float(np.median(np.abs(r - np.median(r))))
    assert cal2.scales[7][0] == pytest.approx(1.4826 * mad)


def test_score_and_bounds():
    cal = ConformalDR.fit_scales([], alpha=0.1, n_min=1, s_min=1e-6)
    cal.scales = {0: (2.0, 5)}
    cal.q = 3.0
    rec = Record(0, 10.0, 16.0, 99.0)
    assert cal.score(rec) == pytest.approx(3.0)   # |16-10|/2
    tb, ok = cal.bound(0, 10.0)
    assert ok and tb == pytest.approx(10.0 + 2.0 * 3.0)
    tb2, ok2 = cal.bound(1, 10.0)                 # unsupported ctx
    assert not ok2 and tb2 == math.inf


def test_admit_guards_and_ladder():
    cal = ConformalDR.fit_scales([], alpha=0.1, n_min=3, s_min=1e-6)
    cal.scales = {0: (1.0, 2)}                   # below n_min
    adm, info = cal.admit(0, 5.0, 100.0)
    assert not adm and info["reason"] == "unsupported_context"
    cal.scales[0] = (1.0, 5)
    cal.q = math.inf
    adm, info = cal.admit(0, 5.0, 100.0)
    assert not adm and info["reason"] == "infinite_quantile"
    cal.q = 2.0
    adm, info = cal.admit(0, 5.0, 100.0)          # 5 + 1*2 = 7 <= 100
    assert adm and info["reason"] == "admitted"
    adm, info = cal.admit(0, 99.0, 100.0)         # 99+2 > 100
    assert not adm and info["reason"] == "deadline_bound"


def test_fit_quantile_rejects_unsupported_cal_context():
    cal = ConformalDR.fit_scales([], alpha=0.1, n_min=5, s_min=1e-6)
    cal.scales = {0: (1.0, 5)}
    recs = _recs(1, [0.0], [1.0], [99.0])         # ctx 1 never piloted
    with pytest.raises(ValueError):
        cal.fit_quantile(recs)


def test_coverage_simulation_iid():
    rng = np.random.default_rng(7)
    alpha = 0.1
    n_cal = 400
    cal_scores = np.abs(rng.normal(0, 1, n_cal))
    # calibrator fed through records with unit scales ctx 0
    cal = ConformalDR.fit_scales([], alpha=alpha, n_min=1, s_min=1e-9)
    cal.scales = {0: (1.0, n_cal)}
    recs = _recs(0, [0.0] * n_cal, cal_scores.tolist(), [99.0] * n_cal)
    cal.fit_quantile(recs)
    test = np.abs(rng.normal(0, 1, 4000))
    tres_recs = _recs(0, [0.0] * len(test), test.tolist(), [99.0] * len(test))
    bounds = [cal.bound(0, 0.0)[0] for _ in tres_recs]
    cov = np.mean([r.t_real <= b for r, b in zip(tres_recs, bounds)])
    assert cov >= 1.0 - alpha - 0.03
    assert cov <= 1.0 - alpha + 0.05


def test_fit_split_disjoint_pools():
    # Scale-pool records have zero residual (floored scale), quantile-pool
    # records carry the scores; q must come from the quantile sub-pool only.
    n = 30
    scale_recs = _recs(0, [5.0] * 18, [5.0] * 18, [99.0] * 18)   # zero residual
    quant_recs = _recs(0, [0.0] * 12, list(range(1, 13)), [99.0] * 12)
    split = ConformalDR.fit_split(scale_recs + quant_recs, alpha=0.1,
                                  n_min=1, s_min=1e-6)
    # 18 scale records (floor scale 1e-6), 12 quant records; scores are
    # already normalised by the scale; k = ceil(13*0.9) = 12 -> 12th smallest
    # score = 12 / 1e-6 = 12e6
    assert split.scales[0][0] == pytest.approx(1e-6)
    assert split.q == pytest.approx(12e6)

    # Quantile pool too small for the order statistic -> cease admission.
    recs20 = _recs(0, [0.0] * 20, list(range(1, 21)), [99.0] * 20)
    split20 = ConformalDR.fit_split(recs20, alpha=0.1, n_min=1, s_min=1e-6)
    # 12 quant records ... actually 20 -> 12 scale, 8 quant; k = ceil(9*0.9) = 9 > 8
    assert split20.q == math.inf


def test_fit_split_coverage_simulation_iid():
    rng = np.random.default_rng(11)
    alpha = 0.1
    n_cal = 800
    cal = ConformalDR.fit_scales([], alpha=alpha, n_min=1, s_min=1e-9)
    cal.scales = {0: (1.0, n_cal)}
    recs = _recs(0, [0.0] * n_cal, np.abs(rng.normal(0, 1, n_cal)).tolist(),
                 [99.0] * n_cal)
    split = ConformalDR.fit_split(recs, alpha=alpha, n_min=1, s_min=1e-9)
    test = np.abs(rng.normal(0, 1, 4000))
    tres_recs = _recs(0, [0.0] * len(test), test.tolist(), [99.0] * len(test))
    bounds = [split.bound(0, 0.0)[0] for _ in tres_recs]
    cov = np.mean([r.t_real <= b for r, b in zip(tres_recs, bounds)])
    assert cov >= 1.0 - alpha - 0.03
    assert cov <= 1.0 - alpha + 0.05


def test_gaussian_comparator():
    g = GaussianDR(beta=1.645)
    assert g.bound(10.0, 2.0) == pytest.approx(10.0 + 1.645 * 2.0)
    adm, info = g.admit(10.0, 2.0, 20.0)
    assert adm
    adm, info = g.admit(10.0, 2.0, 10.0)
    assert not adm and info["reason"] == "deadline_bound"


def test_diagnostics_shape():
    recs = _recs(0, [10.0, 10.0], [11.0, 30.0], [50.0, 50.0])
    bounds = [(11.5, True), (math.inf, False)]
    d = empirical_miss_rate(recs, bounds)
    assert d["n"] == 2.0
    assert d["n_admitted"] == 1.0
    assert d["miss_rate_admitted"] == 0.0     # 30>50? no: 30<=50 miss false
    assert d["miss_rate_raw"] == 0.0
    recs2 = _recs(0, [10.0], [60.0], [50.0])
    d2 = empirical_miss_rate(recs2, [(12.0, True)])
    assert d2["miss_rate_admitted"] == 1.0
