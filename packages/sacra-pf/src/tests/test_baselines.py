"""Phase 3 checkpoint tests: 8 baselines + 4 ablations."""
import numpy as np
import pytest

from sacra.config import SystemConfig
from sacra.core.dag import random_workflow
from sacra.core.network import Network
from sacra.core.evaluate import EpisodeState
from sacra.baselines.registry import (make_baseline_harness, BASELINE_METHODS,
                                      ABLATIONS, ABLATION_FLAGS)
from sacra.ablations.ablations import ablation_summary
from sacra.select.calibration import run_lifecycle

CFG = SystemConfig()
SEED = 20260927


def _episodes(net, n_ep=4, per_ep=14, seed=SEED):
    rng = np.random.default_rng(seed)
    eps = []
    for e in range(n_ep):
        arrs = [random_workflow(rng, wid=e * 100 + i,
                                vehicle_id=int(rng.integers(0, len(net.vehicles))),
                                arrival=float(rng.uniform(0, 18)), cfg=CFG)
                for i in range(per_ep)]
        eps.append(sorted(arrs, key=lambda w: w.arrival))
    return eps


def test_all_baselines_act_learn_and_record():
    net = Network(CFG, 25, np.random.default_rng(SEED), 24)
    eps = _episodes(net, n_ep=3, per_ep=10)
    for name in BASELINE_METHODS:
        harness = make_baseline_harness(name, CFG, net, seed=SEED)
        recs, decs = [], []
        state = EpisodeState.create(CFG, net)
        for ep in eps:
            n_fail = harness.run_episode(ep, state, ctx=1, learn=True,
                                         records=recs, decisions=decs)
            assert n_fail >= 0
        assert len(decs) == 30, name
        assert all(d.reason != "" for d in decs)
        assert len(recs) >= 1, f"{name} never executed a workflow"


def test_baseline_decide_time_bounded():
    net = Network(CFG, 25, np.random.default_rng(SEED), 24)
    harness = make_baseline_harness("DDPG-TTORA", CFG, net, seed=SEED)
    ep = _episodes(net, n_ep=1, per_ep=6)[0]
    state = EpisodeState.create(CFG, net)
    decs = []
    harness.run_episode(ep, state, ctx=1, learn=True, decisions=decs)
    assert max(d.decide_ms for d in decs) < 50.0     # learners stay cheap


def test_ablation_flags_complete():
    assert set(ABLATION_FLAGS) == set(ABLATIONS)
    summary = ablation_summary()
    assert len(summary) == 4
    for k, v in summary.items():
        assert len(v["flags"]) == 1 and v["description"]


@pytest.mark.parametrize("abl", ABLATIONS)
def test_each_ablation_runs_own_lifecycle(abl):
    net = Network(CFG, 45, np.random.default_rng(SEED), 24)
    n_need = CFG.pilot_episodes + len(CFG.weight_grid) + CFG.test_episodes
    eps = _episodes(net, n_ep=n_need, per_ep=12, seed=SEED + 11)
    out = run_lifecycle(CFG, net, eps, ctx=1, seed=SEED,
                        **ABLATION_FLAGS[abl])
    assert len(out.decisions_test) > 0
    # no-conformal must never emit a conformal bound
    if abl == "ABL-no-conformal":
        assert all(d.t_bound == d.t_hat for d in out.decisions_test
                   if d.admitted)
    if abl == "ABL-no-handover":
        assert all((d.topo is None) or (d.topo.kind != 2)
                   for d in out.decisions_test)


def test_sacra_vs_baselines_interface_parity():
    """Both harnesses must emit decisions with the same required fields."""
    net = Network(CFG, 25, np.random.default_rng(SEED), 24)
    from sacra.select.policy import SACRAPolicy
    from sacra.core.evaluate import EpisodeState
    eps = _episodes(net, n_ep=1, per_ep=6)
    pol = SACRAPolicy(CFG, cf=None, use_conformal=False)
    state = EpisodeState.create(CFG, net)
    d1 = pol.decide(eps[0][0], net, state, ctx=1)
    harness = make_baseline_harness("EMOTO", CFG, net, seed=SEED)
    decs = []
    harness.run_episode(eps[0], EpisodeState.create(CFG, net), ctx=1,
                        learn=False, decisions=decs)
    d2 = decs[0]
    for f in ("wf", "admitted", "topo_name", "t_hat", "e_hat", "reason",
              "n_cands", "decide_ms"):
        assert hasattr(d1, f) and hasattr(d2, f)


# ------------------------------------------------- paired-stream seeds -----
def test_cell_seed_protocol_pairs_streams():
    """P0-2 protocol: the arrival-stream seed depends ONLY on
    (GLOBAL_SEED, density, rep) so all methods at a cell share identical
    streams; the method hash offsets only the policy/replay generator."""
    from sacra.experiments.runner import _cell_seeds
    methods = ["SACRA-PF", "EMOTO", "Dist-TD3", "ABL-no-conformal"]
    for d, r in ((30, 0), (90, 7), (150, 29)):
        streams = {_cell_seeds(m, d, r)[0] for m in methods}
        assert len(streams) == 1                 # identical stream seed
        mseeds = {_cell_seeds(m, d, r)[1] for m in methods}
        assert len(mseeds) == len(methods)       # distinct method seeds
        assert streams.pop() != list(mseeds)[0]  # and offset from stream
    # deterministic + distinct across cells
    assert _cell_seeds("SACRA-PF", 60, 3) == _cell_seeds("SACRA-PF", 60, 3)
    assert _cell_seeds("SACRA-PF", 60, 3)[0] != _cell_seeds("SACRA-PF", 90, 3)[0]


def test_baseline_replay_failures_counted_not_swallowed():
    """P1-1: the harness returns its per-episode replay-failure count and
    the runner contract counts test-phase failures as admitted-but-failed
    (training-phase failures never enter the metrics)."""
    net = Network(CFG, 25, np.random.default_rng(SEED), 24)
    eps = _episodes(net, n_ep=1, per_ep=6)
    harness = make_baseline_harness("EMOTO", CFG, net, seed=SEED)
    out = harness.run_episode(eps[0], EpisodeState.create(CFG, net), ctx=1,
                              learn=False)
    assert isinstance(out, int) and out >= 0


def test_zero_admission_service_is_nan():
    """Metric convention: service metrics are CONDITIONAL on admission.
    A repetition that admits nothing contributes no service observation
    (NaN, excluded from means by aggregate_reps) instead of being scored
    0.0 -- the same convention coverage already uses."""
    from sacra.experiments.metrics import cell_metrics, aggregate_reps

    m_empty = cell_metrics([], n_arrivals=36, n_replay_fail=0,
                           decide_ms=1.0)
    assert m_empty["admitted"] == 0
    assert np.isnan(m_empty["R_service"])
    assert np.isnan(m_empty["R_miss"])
    assert m_empty["R_adm"] == 0.0          # zero admissions IS zero R_adm
    # aggregation excludes the empty rep from service means
    m_full = cell_metrics([], n_arrivals=36, n_replay_fail=2,
                          decide_ms=1.0)
    # a rep with records: 1 admitted, 1 hit
    class _R:
        t_real, e_real = 1.0, 1.0
        t_bound, e_bound = 2.0, 2.0
        deadline = 3.0
        covered = 1
    m_one = cell_metrics([_R()], n_arrivals=36, n_replay_fail=0,
                         decide_ms=1.0)
    agg = aggregate_reps([m_empty, m_one])
    assert agg["R_service"] == pytest.approx(m_one["R_service"])
    assert agg["n_reps"] == 2
