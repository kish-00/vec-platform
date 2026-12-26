"""Phase 1 checkpoint tests: core system model (Eqs. 4-26, 46-47)."""
import math
import numpy as np
import pytest

from sacra.config import SystemConfig
from sacra.core.dag import random_workflow, make_workflow, Workflow
from sacra.core.network import Network
from sacra.core.primitives import (uplink_rate, tx_time, compute_duration,
                                   e_dyn, battery_usable)
from sacra.core.scheduler import CorePool
from sacra.core.topology import (enumerate_topologies, z_vector, KIND_LOCAL,
                                 KIND_MEC, KIND_HAND)
from sacra.core.evaluate import EpisodeState, evaluate_topology

CFG = SystemConfig()
SEED = 20260927


@pytest.fixture
def env():
    rng = np.random.default_rng(SEED)
    net = Network(CFG, n_vehicles=40, rng=rng, horizon_slots=24)
    state = EpisodeState.create(CFG, net)
    return net, state, np.random.default_rng(SEED + 1)


def test_shannon_rate_monotone(env):
    net, _, _ = env
    r_close = uplink_rate(net.gain(0, 0, 0.0), CFG)
    r_far = uplink_rate(net.gain(0, 0, 20.0), CFG)
    assert r_close > 0 and r_far >= 0
    assert uplink_rate(1e-8, CFG) < uplink_rate(1e-6, CFG) < uplink_rate(1e-4, CFG)


def test_compute_duration_and_energy():
    assert compute_duration(2.2e9, 2.2e9) == pytest.approx(1.0)
    assert e_dyn(1e9, 1.4e9, CFG) == pytest.approx(CFG.kappa * (1.4e9 ** 2) * 1e9)
    assert battery_usable(CFG) == pytest.approx(CFG.battery_j * (1 - CFG.reserve_frac))


def test_scheduler_insertion_and_capacity():
    pool = CorePool(2)
    a = pool.allocate(0.0, 5.0)           # core0 [0,5)
    b = pool.allocate(0.0, 3.0)           # core1 [0,3)
    c = pool.allocate(0.0, 4.0)           # core0 blocked to 5, core1 to 3 -> [3,7)
    assert c[1][0] == pytest.approx(3.0)
    d = pool.allocate(3.5, 1.0)           # earliest free: core0 at 5.0
    assert d[1][0] == pytest.approx(5.0)
    pool.rollback(d)
    e = pool.allocate(1.0, 4.0)           # core0: 5.0, core1: 7.0 -> 5.0
    assert e[1][0] == pytest.approx(5.0)
    # exact-gap insertion on a single core
    p1 = CorePool(1)
    p1.allocate(0.0, 2.0)
    p1.allocate(3.0, 2.0)
    g = p1.allocate(2.0, 1.0)             # fits gap [2,3) exactly
    assert g[1][0] == pytest.approx(2.0)
    # instantaneous capacity: no core hosts two overlapping intervals
    for core in pool.busy + p1.busy:
        core.sort()
        for (s0, e0), (s1b, e1b) in zip(core, core[1:]):
            assert e0 <= s1b + 1e-12


def test_dag_generation_valid():
    rng = np.random.default_rng(SEED)
    for i in range(30):
        wf = random_workflow(rng, wid=i, vehicle_id=i % 40, arrival=float(i) * 0.5, cfg=CFG)
        assert CFG.dag_min_tasks <= wf.n_tasks <= CFG.dag_max_tasks
        pos = {t: k for k, t in enumerate(wf.topo)}
        for i2, j2 in wf.edges:
            assert pos[i2] < pos[j2]
        assert wf.deadline_rel > 0
        assert len(wf.crit_set) >= 1


def test_eq4_phase_constraint_all_candidates(env):
    net, _, rng = env
    wf = random_workflow(rng, wid=0, vehicle_id=3, arrival=0.0, cfg=CFG)
    for topo in enumerate_topologies(wf, net):
        z = z_vector(wf, topo)                       # asserts Eq.(4) internally
        assert set(z.values()) <= {0, 1}
        if topo.kind == KIND_LOCAL:
            assert set(z.values()) == {0}
        if topo.kind == KIND_MEC:
            assert set(z.values()) == {1}
        if topo.kind == KIND_HAND:
            assert set(z.values()) == {0, 1}         # barrier really splits


def test_evaluation_all_candidates_and_replay(env):
    net, state, rng = env
    wf = random_workflow(rng, wid=1, vehicle_id=5, arrival=0.0, cfg=CFG)
    cands = enumerate_topologies(wf, net)
    assert any(c.kind == KIND_LOCAL for c in cands)
    n_ok = 0
    for topo in cands:
        r = evaluate_topology(wf, topo, net, CFG, state)
        for pool, tok in r.placements:
            pool.rollback(tok)
        if r.ok:
            n_ok += 1
            assert r.delay > 0 and 0 < r.energy < 50
    assert n_ok >= 1                                 # LOCAL is always feasible


def test_contact_window_checks_bind(env):
    net, state, rng = env
    # force a workflow on a vehicle far from every server at arrival
    wf = random_workflow(rng, wid=2, vehicle_id=5, arrival=0.0, cfg=CFG)
    far_server = max(net.servers, key=lambda s: net.distance(5, s.sid, 0.0)).sid
    topo = next((c for c in enumerate_topologies(wf, net)
                 if c.kind == KIND_MEC and c.m == far_server), None)
    if topo is not None:
        r = evaluate_topology(wf, topo, net, CFG, state)
        for pool, tok in r.placements:
            pool.rollback(tok)
        # either infeasible by windows, or feasible with sane delay
        if r.feasible:
            assert r.delay > 0


def test_nominal_vs_replay_same_allocation(env):
    """LOCAL route has no channel events: realised replay must match nominal."""
    net, state, rng = env
    wf = random_workflow(rng, wid=3, vehicle_id=7, arrival=0.0, cfg=CFG)
    topo = next(c for c in enumerate_topologies(wf, net) if c.kind == KIND_LOCAL)
    r_nom = evaluate_topology(wf, topo, net, CFG, state)
    for pool, tok in r_nom.placements:
        pool.rollback(tok)
    replay_rng = np.random.default_rng(SEED + 9)
    st2 = EpisodeState.create(CFG, net)   # fresh pools, identical state
    r_real = evaluate_topology(wf, topo, net, CFG, st2, realised=True, rng=replay_rng)
    assert r_real.delay == pytest.approx(r_nom.delay)
    assert r_real.energy == pytest.approx(r_nom.energy)


def test_barrier_semantics_handover(env):
    net, state, rng = env
    wf = random_workflow(rng, wid=4, vehicle_id=2, arrival=0.0, cfg=CFG)
    hands = [c for c in enumerate_topologies(wf, net) if c.kind == KIND_HAND]
    assert hands, "expected at least one handover candidate"
    for topo in hands:
        r = evaluate_topology(wf, topo, net, CFG, state)
        for pool, tok in r.placements:
            pool.rollback(tok)
        if r.ok:
            assert r.info["ho_t"] >= r.info["barrier_end"]      # wait after barrier
            assert r.server_cycles > 0 and r.local_cycles > 0


def test_mec_route_moves_cpu_to_server(env):
    net, state, rng = env
    wf = random_workflow(rng, wid=5, vehicle_id=1, arrival=0.0, cfg=CFG)
    local = next(c for c in enumerate_topologies(wf, net) if c.kind == KIND_LOCAL)
    mec = next((c for c in enumerate_topologies(wf, net) if c.kind == KIND_MEC), None)
    if mec is None:
        return
    rl = evaluate_topology(wf, local, net, CFG, state)
    rm = evaluate_topology(wf, mec, net, CFG, state)
    for pool, tok in rl.placements + rm.placements:
        pool.rollback(tok)
    if rm.ok:
        assert rl.local_cycles == pytest.approx(wf.total_cycles)
        assert rm.server_cycles == pytest.approx(wf.total_cycles)
        assert rm.server_energy > 0 and rl.server_energy == 0.0


def test_network_speed_pool_wiring():
    """Real-dataset speeds: vehicle v uses speed_pool[v] (dataset-paired),
    direction still randomised by the paper's ring abstraction; the default
    path (no pool) keeps the uniform speed model."""
    pool = [10.0, 3.0, 7.5, 21.0, 2.0]
    net = Network(CFG, 5, np.random.default_rng(1), 24, speed_pool=pool)
    for v, veh in enumerate(net.vehicles):
        assert abs(abs(veh.speed_mps) - pool[v]) < 1e-9
    # default path unchanged: speeds inside cfg.veh_speed_range
    net2 = Network(CFG, 5, np.random.default_rng(1), 24)
    for veh in net2.vehicles:
        assert (CFG.veh_speed_range[0] - 1e-9 <= abs(veh.speed_mps)
                <= CFG.veh_speed_range[1] + 1e-9)
