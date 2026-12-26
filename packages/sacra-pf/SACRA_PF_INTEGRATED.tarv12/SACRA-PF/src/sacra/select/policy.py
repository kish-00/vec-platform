"""Algorithm 1: per-arrival route selection + calibrated admission (paper §V).

Per arrival workflow:
  1. enumerate candidate topologies (LOCAL / SINGLE_MEC / HANDOVER, Eq. 4);
  2. evaluate each nominally on the live pools (Eq. 46), roll back placements;
  3. filter feasible (contact windows Eq. 26a-d) and provisionable (Eq. 39-40);
  4. Pareto non-dominated filter (Eq. 44) unless ablated;
  5. augmented Tchebycheff preference order over the front (Eq. 45,
     frozen tie-break);
  6. admission ladder: the conformal test (Eq. 55-56) -- or the nominal
     test for the no-conformal ablation / warm-up phase -- is applied to
     candidates in preference order and the FIRST admissible route is
     selected (identical ladder discipline to the baselines' preference
     retry); the arrival is withheld only if no candidate passes;
  7. on admit: realised replay (Eq. 47) commits placements, updates the
     battery account (Eq. 20) and server cycle accounting feeding Eq. (60).

Ablation switches: use_pareto=False, allow_handover=False, use_tt=False,
use_conformal=False (each triggers its own fresh calibration lifecycle).
"""
from dataclasses import dataclass
from time import perf_counter
import math

from ..config import SystemConfig
from ..core.dag import Workflow
from ..core.network import Network
from ..core.evaluate import EpisodeState, evaluate_topology
from ..core.topology import enumerate_topologies
from ..core.primitives import uplink_rate, tx_time
from .pareto import non_dominated, tchebycheff_order, tchebycheff_pick
from .conformal import ConformalModel, Record
from .two_timescale import TwoTimescaleController


@dataclass
class Decision:
    wf: Workflow
    admitted: bool
    topo: object = None            # chosen Topology (execute-ready) or None
    topo_name: str = "-"
    t_hat: float = math.inf
    e_hat: float = math.inf
    t_bound: float = math.inf
    e_bound: float = math.inf
    reason: str = ""
    n_cands: int = 0
    n_feasible: int = 0
    n_adm_tried: int = 0           # ladder depth actually probed
    n_gate_blocked: int = 0        # MEC routes removed by the Eq. 39-40 gate
    decide_ms: float = 0.0


class SACRAPolicy:
    """One configured decision-maker (main method or an ablation variant)."""

    def __init__(self, cfg: SystemConfig, cf: ConformalModel | None = None,
                 tt: TwoTimescaleController | None = None,
                 w_delay: float = 0.5, use_pareto: bool = True,
                 allow_handover: bool = True, use_tt: bool = True,
                 use_conformal: bool = True):
        self.cfg = cfg
        self.cf = cf if use_conformal else None
        self.tt = tt if use_tt else None
        self.w_delay = w_delay
        self.use_pareto = use_pareto
        self.allow_handover = allow_handover

    # ---------------------------------------------------------- Algorithm 1
    def decide(self, wf: Workflow, net: Network, state: EpisodeState,
               ctx: int) -> Decision:
        t0 = perf_counter()
        d = Decision(wf=wf, admitted=False)
        cands = enumerate_topologies(wf, net)
        if not self.allow_handover:
            cands = [c for c in cands if c.kind != 2]
        d.n_cands = len(cands)
        feasible = []
        for topo in cands:
            # cheap pre-prune (Eq. 26a,b,d on the uplink interval) -- avoids
            # full scheduling for certainly-infeasible MEC routes
            if topo.kind == 1:
                r_up = uplink_rate(net.gain(wf.vehicle_id, topo.m, wf.arrival),
                                   self.cfg)
                t_up = tx_time(wf.input_bits, r_up)
                if not net.covers(wf.vehicle_id, topo.m, wf.arrival,
                                  wf.arrival + t_up):
                    continue
            r = evaluate_topology(wf, topo, net, self.cfg, state)
            for pool, tok in r.placements:          # candidate eval: rollback
                pool.rollback(tok)
            if r.ok:
                if self.tt is not None and topo.m >= 0:
                    if not self.tt.gate_ok(topo.m, r.server_cycles):
                        d.n_gate_blocked += 1       # Eq. (39-40) gate removal
                        continue                    # (counted for attribution)
                feasible.append(r)
        d.n_feasible = len(feasible)
        if not feasible:
            d.reason = "no_feasible_route"
            d.decide_ms = (perf_counter() - t0) * 1e3
            return d
        points = [(r.delay, r.energy) for r in feasible]
        if self.use_pareto:                          # Eq. (44)
            idxs = non_dominated(points)
            if not idxs:
                idxs = list(range(len(feasible)))
        else:
            idxs = list(range(len(feasible)))
        pref = tchebycheff_order(points, idxs, self.w_delay,
                                 1.0 - self.w_delay)   # Eq. (45) order
        deadline = wf.deadline_rel          # RELATIVE deadline (delay units)
        batt = state.battery[wf.vehicle_id]
        d.admitted = False
        for rank, cand_i in enumerate(pref, start=1):
            chosen = feasible[cand_i]
            d.topo, d.topo_name = chosen.topo, chosen.topo.name
            d.t_hat, d.e_hat = chosen.delay, chosen.energy
            d.n_adm_tried = rank
            if self.cf is not None:                      # Eq. (55)-(56)
                d.t_bound, d.e_bound = self.cf.bounds(ctx, chosen.delay,
                                                      chosen.energy)
                ok, info = self.cf.admit(ctx, chosen.delay, chosen.energy,
                                         deadline, batt)
                d.reason = info["reason"]
                d.admitted = ok
            else:                                        # nominal admission
                d.t_bound, d.e_bound = chosen.delay, chosen.energy
                if chosen.delay <= deadline and chosen.energy <= batt:
                    d.admitted, d.reason = True, "admitted_nominal"
                else:
                    d.reason = "nominal_bound_fail"
            if d.admitted:
                break
        if d.admitted and self.tt is not None and d.topo.m >= 0:
            self.tt.provision(d.topo.m, chosen.server_cycles)
        d.decide_ms = (perf_counter() - t0) * 1e3
        return d


def execute_admitted(wf: Workflow, dec: Decision, net: Network,
                     state: EpisodeState, cfg: SystemConfig, rng, ctx: int):
    """Realised replay (Eq. 47) of an admitted decision.

    Re-runs the SAME fixed allocation with Rayleigh-faded rates; placements
    are committed (mutating pools), battery (Eq. 20) and server cycle
    counters (feeding Eq. 60) are updated. Returns a conformal Record whose
    (t_hat, e_hat) are the NOMINAL predictions from the decision and whose
    (t_real, e_real) are the realised replay outcomes -- or None if the
    realised replay became infeasible (window violated under fading); the
    runner counts that as a realised service failure.
    """
    r = evaluate_topology(wf, dec.topo, net, cfg, state, realised=True, rng=rng)
    if not r.ok:
        for pool, tok in r.placements:
            pool.rollback(tok)
        return None
    state.battery[wf.vehicle_id] = max(0.0, state.battery[wf.vehicle_id] - r.energy)
    if dec.topo.m >= 0:
        state.executed_cycles[dec.topo.m] += r.server_cycles
    state.n_executed += 1
    return Record(ctx=ctx, t_hat=dec.t_hat, e_hat=dec.e_hat, t_real=r.delay,
                  e_real=r.energy, deadline=wf.deadline_rel,
                  t_bound=dec.t_bound, e_bound=dec.e_bound)
