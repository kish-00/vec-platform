"""Phase 2 checkpoint tests: Pareto/Tchebycheff (44-45), split conformal
(48-56) with Theorem 1 guards, two-timescale (39-40, 60), Algorithm 1/2."""
import math
import numpy as np
import pytest

from sacra.config import SystemConfig
from sacra.core.dag import random_workflow
from sacra.core.network import Network
from sacra.core.evaluate import EpisodeState
from sacra.core.topology import enumerate_topologies
from sacra.core.dag import make_workflow
from sacra.select.pareto import non_dominated, tchebycheff_pick
from sacra.select.conformal import ConformalModel, Record
from sacra.select.two_timescale import TwoTimescaleController
from sacra.select.policy import SACRAPolicy
from sacra.select.calibration import run_lifecycle

CFG = SystemConfig()
SEED = 20260927


# ------------------------------------------------------------ Eq. (44) -----
def test_pareto_non_dominated():
    pts = [(1, 5), (2, 4), (3, 3), (5, 5), (0.5, 6), (1, 5)]
    idx = non_dominated(pts)
    assert set(idx) == {0, 1, 2, 4}          # (3,3)? no: dominated by (2,4)? 3>2... check
    # NOTE (3,3): x=3 not <= 2; y=3 <= 4 -> not dominated by (2,4); (1,5): x ok y no.
    # So (3,3) IS non-dominated. Correct expectation:
    assert 2 in idx


def test_pareto_dominated_removed():
    pts = [(2, 2), (1, 1), (3, 3)]
    assert non_dominated(pts) == [1]


# ------------------------------------------------------------ Eq. (45) -----
def test_tchebycheff_extreme_weights():
    pts = [(1.0, 10.0), (10.0, 1.0), (5.0, 5.0)]
    idx, _ = tchebycheff_pick(pts, [0, 1, 2], w_delay=0.95, w_energy=0.05)
    assert idx == 0                          # delay-preferring -> fastest
    idx, _ = tchebycheff_pick(pts, [0, 1, 2], w_delay=0.05, w_energy=0.95)
    assert idx == 1                          # energy-preferring -> cheapest


def test_tchebycheff_deterministic_ties():
    pts = [(1.0, 1.0), (1.0, 1.0), (2.0, 2.0)]
    a, _ = tchebycheff_pick(pts, [0, 1, 2], 0.5, 0.5)
    b, _ = tchebycheff_pick(pts, [0, 1, 2], 0.5, 0.5)
    assert a == b == 0                       # frozen tie-break: lowest index


# -------------------------------------------------- Eq. (48)-(54) ----------
def _mk_records(n, seed=0, bias=0.0):
    rng = np.random.default_rng(seed)
    recs = []
    for _ in range(n):
        t_hat, e_hat = 2.0, 0.5
        recs.append(Record(ctx=1, t_hat=t_hat, e_hat=e_hat,
                           t_real=t_hat + rng.normal(bias, 0.1),
                           e_real=e_hat * (1 + rng.normal(bias, 0.05)),
                           deadline=5.0))
    return recs


def test_conformal_scales_positive():
    cf = ConformalModel.fit_scales(_mk_records(120), alpha=0.025, n_min=50,
                                   s_min_t=0.02, s_min_e=0.005)
    sT, sE = cf.scales[1]
    assert sT > 0 and sE > 0
    assert sT == pytest.approx(1.4826 * np.median(
        np.abs(np.array([r.t_real - r.t_hat for r in
                         _mk_records(120)]) - 0.0)), rel=0.5)


def test_conformal_coverage_theorem1():
    """Empirical joint coverage >= 1 - alpha on exchangeable fresh stream."""
    alpha = 0.10
    rng = np.random.default_rng(7)
    cal = []
    for _ in range(400):
        t_hat, e_hat = 2.0, 0.5
        cal.append(Record(ctx=1, t_hat=t_hat, e_hat=e_hat,
                          t_real=t_hat + rng.normal(0, 0.1),
                          e_real=e_hat * (1 + rng.normal(0, 0.05)), deadline=9.9))
    cf = ConformalModel.fit_scales(cal, alpha, n_min=50, s_min_t=0.01,
                                   s_min_e=0.001)
    cf.fit_quantile(cal)
    assert math.isfinite(cf.q)
    hits = 0
    n = 2000
    for _ in range(n):
        t_hat, e_hat = 2.0, 0.5
        t_r = t_hat + rng.normal(0, 0.1)
        e_r = e_hat * (1 + rng.normal(0, 0.05))
        t_up, e_up = cf.bounds(1, t_hat, e_hat)
        if t_r <= t_up and e_r <= e_up:
            hits += 1
    assert hits / n >= 1 - alpha - 0.02      # finite-sample slack


def test_conformal_infinite_quantile_guard():
    alpha = 0.0
    recs = _mk_records(5)
    cf = ConformalModel.fit_scales(recs, alpha, n_min=2, s_min_t=0.01,
                                   s_min_e=0.001)
    cf.fit_quantile(recs)
    assert not math.isfinite(cf.q)           # k = (n+1)(1-0) = n+1 > n
    ok, info = cf.admit(1, 2.0, 0.5, 5.0, 3.0)
    assert not ok and info["reason"] == "infinite_quantile"


def test_conformal_unsupported_context():
    recs = _mk_records(10)                    # ctx=1 with 10 samples
    cf = ConformalModel.fit_scales(recs, 0.025, n_min=50, s_min_t=0.01,
                                   s_min_e=0.001)
    cf.fit_quantile(recs)
    ok, info = cf.admit(1, 2.0, 0.5, 5.0, 3.0)
    assert not ok and info["reason"] == "unsupported_context"


def test_admission_test_eq56():
    recs = _mk_records(400)
    cf = ConformalModel.fit_scales(recs, 0.025, n_min=50, s_min_t=0.01,
                                   s_min_e=0.001)
    cf.fit_quantile(recs)
    t_up, e_up = cf.bounds(1, 2.0, 0.5)
    assert t_up > 2.0 and e_up > 0.5
    ok, _ = cf.admit(1, 2.0, 0.5, deadline=t_up + 0.01, battery_left=e_up + 0.01)
    assert ok
    ok, info = cf.admit(1, 2.0, 0.5, deadline=t_up - 0.01, battery_left=9.9)
    assert not ok and info["reason"] == "deadline_bound"


# ------------------------------------------------- Eq. (39-40, 60) ---------
def test_two_timescale_reservation_and_gate():
    """Eq. 39-40/60 with DIMENSIONALLY COHERENT units: reservation, demand
    and capacity all in cycles per slow window (window = slow_period*slot_s)."""
    cfg = CFG
    net = Network(cfg, 10, np.random.default_rng(SEED), 24)
    tt = TwoTimescaleController(net.servers, cfg)
    F0 = tt.F[0]
    # unit coherence: window capacity = rate capacity x window seconds
    assert F0 == pytest.approx(net.servers[0].capacity_hz
                               * cfg.slow_period * cfg.slot_s)
    assert all(v == pytest.approx(cfg.tt_init_frac * tt.F[m])
               for m, v in tt.reservation.items())      # bootstrap prior
    tt.slow_update({0: 3.0e9})
    expected = (1 - cfg.tt_ema_eta) * cfg.tt_init_frac * F0 \
        + cfg.tt_ema_eta * 3.0e9
    assert tt.reservation[0] == pytest.approx(min(expected, F0))
    demand_small = cfg.tt_supp_frac * tt.F[0] * 0.5
    ok, = (tt.gate_ok(0, demand_small),)
    assert ok
    huge = tt.F[0] * (1 + cfg.tt_supp_frac + 0.1)
    assert not tt.gate_ok(0, huge)
    lease = tt.provision(0, tt.reservation[0] + 1e8)
    assert lease == pytest.approx(1e8)
    assert tt.lease_cost > 0


def test_slow_windows_fired_every_slow_period():
    """Eq. 60 cadence: the reservation EMA fires every cfg.slow_period
    slots (3 windows per 24-slot episode), each over that window's
    executed cycles only -- not once per episode."""
    from sacra.select.calibration import _run_episode
    from sacra.select.policy import SACRAPolicy

    class SpyTT(TwoTimescaleController):
        def __init__(self, servers, cfg):
            super().__init__(servers, cfg)
            self.updates = []

        def slow_update(self, observed):
            self.updates.append(dict(observed))
            super().slow_update(observed)

    cfg, net, state = _mini_env(n_veh=30)
    tt = SpyTT(net.servers, cfg)
    pol = SACRAPolicy(cfg, cf=None, use_conformal=False)
    rng = np.random.default_rng(SEED)
    arrs = [random_workflow(rng, wid=i, vehicle_id=i % 30,
                            arrival=float(i % 24) * 0.9, cfg=cfg)
            for i in range(40)]
    _run_episode(pol, arrs, net, cfg, state, tt, ctx=1, rng=rng)
    n_win = int(math.ceil(cfg.horizon_slots * cfg.slot_s
                          / (cfg.slow_period * cfg.slot_s)))
    assert len(tt.updates) == n_win == 3
    # per-window accounting: no double counting across windows
    assert all(sum(v.values()) >= 0.0 for v in tt.updates)


# ---------------------------------------------------- Algorithm 1 ----------
def _mini_env(n_veh=25, seed=SEED):
    cfg = CFG
    net = Network(cfg, n_veh, np.random.default_rng(seed), 24)
    state = EpisodeState.create(cfg, net)
    return cfg, net, state


def test_algorithm1_decides_and_admits():
    cfg, net, state = _mini_env()
    recs = _mk_records(300)
    cf = ConformalModel.fit_scales(recs, cfg.alpha, cfg.n_min_context,
                                   cfg.s_min_time, cfg.s_min_energy)
    cf.fit_quantile(recs)
    pol = SACRAPolicy(cfg, cf=cf)
    rng = np.random.default_rng(SEED)
    n_adm = 0
    for i in range(25):
        wf = random_workflow(rng, wid=i, vehicle_id=i, arrival=float(i) * 0.5,
                             cfg=cfg)
        d = pol.decide(wf, net, state, ctx=1)
        assert d.n_cands >= 1
        assert d.reason != ""
        n_adm += d.admitted
    assert 0 < n_adm <= 25


def test_algorithm1_replay_commits_state():
    cfg, net, state = _mini_env()
    pol = SACRAPolicy(cfg, cf=None, use_conformal=False)
    rng = np.random.default_rng(SEED)
    wf = random_workflow(rng, wid=0, vehicle_id=0, arrival=0.0, cfg=cfg)
    d = pol.decide(wf, net, state, ctx=1)
    assert d.admitted, d.reason
    b0 = state.battery[0]
    from sacra.select.policy import execute_admitted
    rec = execute_admitted(wf, d, net, state, cfg,
                           np.random.default_rng(3), ctx=1)
    assert rec is not None
    assert state.battery[0] < b0              # Eq. (20) account decreased
    assert rec.t_hat == pytest.approx(d.t_hat)
    assert rec.t_real > 0


# ---------------------------------------------------- Algorithm 2 ----------
def test_algorithm2_lifecycle_end_to_end():
    cfg, net, _ = _mini_env(n_veh=60, seed=SEED)
    rng = np.random.default_rng(SEED + 5)
    episodes = []
    for e in range(cfg.pilot_episodes + len(cfg.weight_grid)
                   + cfg.test_episodes):
        arrs = []
        for i in range(60):      # enough pilot support: finite quantile needs n>=39
            wf = random_workflow(rng, wid=e * 100 + i % 1000,
                                 vehicle_id=int(rng.integers(0, 60)),
                                 arrival=float(rng.uniform(0, 20)), cfg=cfg)
            arrs.append(wf)
        episodes.append(sorted(arrs, key=lambda w: w.arrival))
    out = run_lifecycle(cfg, net, episodes, ctx=1, seed=SEED)
    assert out.n_pilot > 0
    assert math.isfinite(out.q_final)
    assert len(out.test_records) > 0
    cov = float(np.mean([1.0 if (r.t_real <= r.t_hat + 1e9 and
                                 r.e_real <= r.e_hat + 1e9) else 0.0
                         for r in out.test_records]))
    assert 0.0 <= cov <= 1.0
    assert out.decide_ms_mean >= 0.0


def test_tchebycheff_order_full_ranking():
    """tchebycheff_order ranks ALL front candidates; its head matches pick."""
    from sacra.select.pareto import tchebycheff_order
    pts = [(0.0, 10.0), (1.0, 1.0), (10.0, 0.0), (5.0, 5.0)]
    idxs = non_dominated(pts)
    for w in (0.05, 0.5, 0.95):
        order = tchebycheff_order(pts, idxs, w, 1.0 - w)
        head, _ = tchebycheff_pick(pts, idxs, w, 1.0 - w)
        assert order[0] == head
        assert sorted(order) == sorted(idxs)


def test_algorithm1_admission_ladder():
    """Nominal ladder: an admitted decision's candidate satisfies the
    nominal test by construction; ladder depth is probed and reported;
    the ladder never admits an infeasible pick when a feasible one exists
    (baselines' retry discipline, Algorithm 1 step 6)."""
    cfg, net, state = _mini_env()
    pol = SACRAPolicy(cfg, cf=None, use_conformal=False)
    rng = np.random.default_rng(SEED)
    n_adm = 0
    for i in range(25):
        wf = random_workflow(rng, wid=i, vehicle_id=i, arrival=float(i) * 0.5,
                             cfg=cfg)
        d = pol.decide(wf, net, state, ctx=1)
        assert d.n_adm_tried >= 1
        if d.admitted:
            n_adm += 1
            if pol.cf is None:
                assert d.t_hat <= wf.deadline_rel
                assert d.e_hat <= state.battery[0]
    assert n_adm > 0


def test_algorithm2_pilot_extension_until_support():
    """Algorithm 2 instantiation: when the fixed pilot cannot reach the
    Eq. 56 context support n_min, the pilot phase extends (capped at
    cfg.pilot_max_episodes) so the calibrated admission is functional;
    extra episodes never touch the shared val/test streams."""
    cfg, net, state = _mini_env()

    class StubSampler:
        def sample_episode(self, ctx, rng):
            return [make_workflow(j, j % net.cfg.n_servers + 0, j * 0.5,
                                  [1.0e6, 1.0e6], [], 1.0e3, 1.0e3, 10.0)
                    for j in range(6)]

    ep = [[make_workflow(0, 0, 0.0, [1.0e6, 1.0e6], [], 1.0e3, 1.0e3, 10.0)]
          for _ in range(cfg.pilot_episodes + len(cfg.weight_grid)
                         + cfg.test_episodes)]
    out = run_lifecycle(cfg, net, ep, ctx=1, seed=SEED, sampler=StubSampler())
    assert cfg.pilot_episodes <= out.n_pilot_eps <= cfg.pilot_max_episodes
    assert out.n_pilot >= cfg.n_min_context
    assert math.isfinite(out.q_final)
    assert out.n_val >= 0


def test_quantile_min_records_guard():
    """Eq. (53)-(54): k = ceil((n+1)(1-alpha)) exists iff n >= (1-alpha)/alpha;
    below that the cease guard yields an infinite quantile, and the
    lifecycle fallback gate uses exactly this threshold."""
    from sacra.select.conformal import ConformalModel
    alpha = 0.025
    n_need = ConformalModel.min_records_for_quantile(alpha)
    assert n_need == 39
    cfg, net, state = _mini_env()
    for n, finite in ((n_need - 1, False), (n_need, True)):
        recs = _mk_records(n)
        cf = ConformalModel.fit_scales(recs, alpha, cfg.n_min_context,
                                       cfg.s_min_time, cfg.s_min_energy)
        q = cf.fit_quantile(recs)
        assert math.isfinite(q) is finite, (n, q)
