"""Shared baseline infrastructure: analytic features, learners, fair harness.

DISCLOSED ADAPTATION PROTOCOL (paper §VII / experiments section):
All baselines are simulator adaptations at the same decision interface as
SACRA-PF: they choose among the SAME enumerated candidate topologies, are
evaluated by the SAME insertion scheduler (Eq. 10), the SAME contact-window
feasibility (Eq. 26a-d), the SAME realised replay (Eq. 47), and the SAME
nominal admission rule. DRL-style methods use lightweight NumPy learners
(linear / one-hidden-layer) with disclosed budgets (cfg.bl_*). Their internal
predictors are queue-naive analytic estimates -- they do NOT see the
scheduler's prediction, only features.

Reward shared by all learners:
    r = 1[hit] - 0.5 * t_real/D - 0.3 * e_real/B_usable
with hit = (t_real <= deadline); rejected arrivals give r = -0.25.
"""
import math
from collections import deque
import numpy as np

from ..config import SystemConfig
from ..core.dag import Workflow
from ..core.network import Network
from ..core.evaluate import EpisodeState, evaluate_topology
from ..core.topology import enumerate_topologies, KIND_LOCAL, KIND_MEC, KIND_HAND
from ..core.primitives import (uplink_rate, tx_time, compute_duration,
                               local_speed, e_dyn, e_tx, e_rx)
from ..select.policy import Decision, execute_admitted

FEAT_DIM = 9
MAX_CANDS = 1 + 5 + 10          # LOCAL + up to 5 MEC + up to 10 handover cuts


def analytic_est(wf: Workflow, topo, net: Network, cfg: SystemConfig,
                 load_frac: float):
    """Queue-naive analytic (delay, energy) estimate for one candidate."""
    vid = wf.vehicle_id
    rate0 = uplink_rate(net.gain(vid, topo.m, wf.arrival), cfg) if topo.m >= 0 else 0.0
    if topo.kind == KIND_LOCAL:
        t = sum(compute_duration(wf.tasks[t2].cycles,
                                 local_speed(t2 in wf.crit_set, cfg))
                for t2 in wf.topo)
        e = sum(e_dyn(wf.tasks[t2].cycles, local_speed(t2 in wf.crit_set, cfg), cfg)
                for t2 in wf.topo)
        return t, e
    if topo.kind == KIND_MEC:
        srv = net.servers[topo.m]
        t_up = tx_time(wf.input_bits, max(rate0, 1.0))
        comp = max(wf.total_cycles / (srv.cores * srv.f_core_hz),
                   max(compute_duration(wf.tasks[t2].cycles, srv.f_core_hz)
                       for t2 in wf.crit_set))
        t_dn = tx_time(wf.output_bits, max(rate0, 1.0))
        return t_up + comp + t_dn, e_tx(t_up, cfg) + e_rx(t_dn, cfg)
    # HANDOVER: vehicle phase + barrier + migration + server phase
    srv = net.servers[topo.m]
    crit0 = [t2 for t2 in wf.crit_set if wf.depths[t2] <= topo.cut_level]
    t_loc = sum(compute_duration(wf.tasks[t2].cycles,
                                 local_speed(True, cfg)) for t2 in crit0)
    e_loc = sum(e_dyn(wf.tasks[t2].cycles, local_speed(t2 in wf.crit_set, cfg), cfg)
                for t2 in wf.topo if wf.depths[t2] <= topo.cut_level)
    t_up = tx_time(max(wf.input_bits * 0.5, cfg.mig_bits), max(rate0, 1.0))
    t_mig = tx_time(cfg.mig_bits, max(rate0, 1.0))
    ph1 = [t2 for t2 in wf.topo if wf.depths[t2] > topo.cut_level]
    cyc1 = sum(wf.tasks[t2].cycles for t2 in ph1)
    comp = cyc1 / (srv.cores * srv.f_core_hz)
    t_dn = tx_time(wf.output_bits, max(rate0, 1.0))
    t = t_loc + t_up + cfg.ho_signal_s + t_mig + comp + t_dn
    e = e_loc + e_tx(t_up, cfg) + e_tx(t_mig, cfg) + e_rx(t_dn, cfg)
    return t, e


def candidate_features(wf: Workflow, topo, net: Network, cfg: SystemConfig,
                       load_frac: float, w_hint: float = 0.5,
                       local_state=None) -> np.ndarray:
    """Feature vector phi(s, a) for learners (queue-naive, no scheduler).

    local_state is a 3-tuple; slot 1 carries the vehicle's REMAINING
    BATTERY FRACTION in [0, 1] (feature 9 below) -- keep writer and reader
    aligned."""
    t_est, e_est = analytic_est(wf, topo, net, cfg, load_frac)
    load = load_frac if topo.m >= 0 else 0.0
    ls = local_state if local_state is not None else (0.0, 1.0, 0.0)
    return np.array([
        1.0,
        min(t_est / max(wf.deadline_rel, 1e-6), 10.0),
        min(e_est / max(cfg.battery_usable_j, 1e-6), 10.0),
        load,
        1.0 if topo.kind == KIND_LOCAL else 0.0,
        1.0 if topo.kind == KIND_HAND else 0.0,
        math.log1p(wf.input_bits) / 16.0,
        len(wf.crit_set) / max(wf.n_tasks, 1),
        ls[1],                    # remaining battery fraction (slot 1)
    ], dtype=float)


def reward_from(rec, missed: bool, rejected: bool,
                b_usable: float = 1.0) -> float:
    """Shared learner reward; energy normalised by the CONFIG battery
    budget (cfg.battery_usable_j -- passed by the harness), never a
    hard-coded constant."""
    if rejected:
        return -0.25
    hit = (not missed) and rec.t_real <= rec.deadline
    return (1.0 if hit else -1.0) - 0.5 * (rec.t_real / max(rec.deadline, 1e-6)) \
        - 0.3 * (rec.e_real / max(b_usable, 1e-6))


class ReplayBuffer:
    def __init__(self, cap: int, dim: int, seed: int = 0):
        self.buf = deque(maxlen=cap)
        self.rng = np.random.default_rng(seed)
        self.dim = dim

    def add(self, phi, reward):
        self.buf.append((phi, reward))

    def sample(self, n: int):
        idx = self.rng.integers(0, len(self.buf), size=min(n, len(self.buf)))
        phis = np.stack([self.buf[i][0] for i in idx])
        rs = np.array([self.buf[i][1] for i in idx])
        return phis, rs

    def __len__(self):
        return len(self.buf)


class LinearModel:
    """Tiny ridge-regression head used by critics and value baselines."""
    def __init__(self, dim: int, lr: float, seed: int = 0):
        self.w = np.zeros(dim)
        self.lr = lr

    def predict(self, phi):
        return float(phi @ self.w)

    def update(self, phi, target):
        err = target - float(phi @ self.w)
        self.w += self.lr * err * phi
        return err * err


class MLPTwoLayer:
    """One-hidden-layer regressor (tanh) -- the DRL baselines' network body."""
    def __init__(self, dim: int, hidden: int, lr: float, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.1, size=(dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = np.zeros(hidden)
        self.lr = lr

    def forward(self, phi):
        h = np.tanh(phi @ self.W1 + self.b1)
        return float(h @ self.W2), h

    def update(self, phi, target):
        y, h = self.forward(phi)
        err = target - y
        dW2 = err * h
        dh = err * self.W2 * (1.0 - h * h)
        self.W2 += self.lr * dW2
        self.W1 += self.lr * np.outer(phi, dh)
        self.b1 += self.lr * dh
        return err * err


class BaselineHarness:
    """Runs one baseline method over an episode with the shared protocol:
    same candidates, same scheduler, same windows, same admission, same replay."""

    def __init__(self, method, cfg: SystemConfig, net: Network, seed: int = 0):
        self.m = method
        self.cfg = cfg
        self.net = net
        self.load_ema = {s.sid: 0.0 for s in net.servers}
        self.rng = np.random.default_rng(seed)

    def _load_frac(self, sid: int) -> float:
        return self.load_ema[sid] / max(self.net.servers[sid].capacity_hz, 1.0)

    def run_episode(self, arrivals, state: EpisodeState, ctx: int,
                    learn: bool = True, records=None, decisions=None):
        from ..select.conformal import Record
        n_fail = 0
        for wf in arrivals:
            # decide_ms covers the FULL decision path -- candidate
            # enumeration, feature build, learner act, preference ladder,
            # admission check -- matching the SACRA-PF decide() scope
            # (replay and learning excluded, as there).
            t0 = _pc()
            cands = enumerate_topologies(wf, self.net)
            phis = [candidate_features(wf, c, self.net, self.cfg,
                                       self._load_frac(c.m) if c.m >= 0 else 0.0,
                                       local_state=self._local_state(wf, state))
                    for c in cands]
            a = self.m.act(wf, cands, phis, self, train=learn)
            chosen, r_nom, rejected = None, None, False
            order = self.m.preference_order(a, len(cands))
            for ai in order:
                rr = evaluate_topology(wf, cands[ai], self.net, self.cfg, state)
                for pool, tok in rr.placements:
                    pool.rollback(tok)
                if rr.ok:
                    chosen, r_nom = cands[ai], rr
                    break
            if chosen is None:
                rejected = True
            ms = (_pc() - t0) * 1e3
            dec = Decision(wf=wf, admitted=False, topo=chosen,
                           topo_name=chosen.name if chosen else "-",
                           t_hat=r_nom.delay if r_nom else math.inf,
                           e_hat=r_nom.energy if r_nom else math.inf,
                           reason="no_feasible_route" if rejected else "",
                           n_cands=len(cands), decide_ms=ms)
            rec = None
            if not rejected:
                batt = state.battery[wf.vehicle_id]
                if r_nom.delay <= wf.deadline_rel and r_nom.energy <= batt:
                    dec.admitted, dec.reason = True, "admitted_nominal"
                    rec = execute_admitted(wf, dec, self.net, state, self.cfg,
                                           self.rng, ctx)
                    if rec is None:
                        n_fail += 1
                        rejected = True
                else:
                    dec.reason = "nominal_bound_fail"
            if learn:
                rw = reward_from(rec,
                                 missed=False if rec is None else
                                 rec.t_real > rec.deadline,
                                 rejected=(rec is None),
                                 b_usable=self.cfg.battery_usable_j)
                self.m.learn(wf, phis, a, rw)
                if rec is not None and chosen.m >= 0:
                    # EMA of recent demand placed on the serving server
                    self.load_ema[chosen.m] = 0.8 * self.load_ema[chosen.m] \
                        + 0.2 * wf.total_cycles
            if records is not None and rec is not None:
                records.append(rec)
            if decisions is not None:
                decisions.append(dec)
        return n_fail

    def _local_state(self, wf: Workflow, state: EpisodeState):
        """(reserved, remaining battery fraction in [0,1], reserved).
        Slot 1 is read by candidate_features -- keep them aligned."""
        full = max(self.cfg.battery_usable_j, 1e-9)
        frac = state.battery.get(wf.vehicle_id, full) / full
        return (0.0, min(max(frac, 0.0), 1.0), 0.0)


def _pc():
    from time import perf_counter
    return perf_counter()
