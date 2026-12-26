"""End-to-end route evaluation and realised replay (paper §III-F, Eq. 46-47).

Nominal prediction (46): deterministic evaluation on mean channel gains with
the insertion scheduler -- produces (T_hat, E_hat) for a candidate topology.

Realised replay (47): the SAME fixed allocation (topology, speeds, core
assignment order) is re-placed on the live resource pools with per-event
Rayleigh-faded rates; produces the realised (T, E) that actually happens.

Communication pieces:
  Eq.(11) dependency transfer across contexts via the access link at the
          global barrier (phase-0 outputs needed by phase-1); the transfer
          carries the session-state bits and must COMPLETE before phase-1
          execution starts.
  Eq.(13) handover wait: slot alignment + signalling delay.
  Eq.(25) state migration completion: mig_bits / uplink rate from the HO
          instant; phase-1 also waits for this.
  Eq.(26a-d) contact-window feasibility: every link-active interval
          [a, b] must lie inside a single contact window (a >= w0, b <= w1),
          the HO instant inside the transfer window, windows well-formed.
  Eq.(17-18) vehicle-side energy: barrier upload (dependency outputs +
          session state, transmitted ONCE), downlink receive.
"""
from dataclasses import dataclass, field
import math

from ..config import SystemConfig
from .dag import Workflow
from .network import Network
from .primitives import (uplink_rate, realised_rate, tx_time, compute_duration,
                         local_speed, e_dyn, e_tx, e_rx)
from .scheduler import CorePool
from .topology import Topology, KIND_LOCAL, KIND_MEC, KIND_HAND, z_vector


@dataclass
class EpisodeState:
    """Live resource state for one episode: pools, battery, accounting."""
    cfg: SystemConfig
    net: Network
    veh_pools: dict = field(default_factory=dict)     # vid -> CorePool(1)
    srv_pools: dict = field(default_factory=dict)     # sid -> CorePool(cores)
    battery: dict = field(default_factory=dict)       # vid -> remaining usable J
    executed_cycles: dict = field(default_factory=dict)  # sid -> cycles since slow tick
    supp_cost: float = 0.0
    n_executed: int = 0

    @classmethod
    def create(cls, cfg: SystemConfig, net: Network) -> "EpisodeState":
        st = cls(cfg=cfg, net=net)
        for v in net.vehicles:
            st.veh_pools[v.vid] = CorePool(1)
            st.battery[v.vid] = cfg.battery_usable_j            # Eq. (20)
        for s in net.servers:
            st.srv_pools[s.sid] = CorePool(s.cores)
            st.executed_cycles[s.sid] = 0.0
        return st


@dataclass
class EvalResult:
    topo: Topology
    feasible: bool
    delay: float = float("inf")          # T (end-to-end, arrival -> last output)
    energy: float = float("inf")         # E (vehicle-accounted, Eq. 18)
    server_energy: float = 0.0
    server_cycles: float = 0.0           # cycles placed on MEC (TT accounting)
    local_cycles: float = 0.0
    placements: list = field(default_factory=list)   # rollback tokens if committed
    info: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.feasible and self.delay < float("inf")


def _within_window(net: Network, vid: int, sid: int, a: float, b: float) -> bool:
    """Eq.(26a,b,d): interval [a,b] inside one window; (26c) checked by caller
    passing the HO instant as part of [a,b]."""
    if b < a:
        return False
    return net.covers(vid, sid, a, b)


def evaluate_topology(wf: Workflow, topo: Topology, net: Network, cfg: SystemConfig,
                      state: EpisodeState, realised: bool = False, rng=None) -> EvalResult:
    """Evaluate one candidate route; returns timing/energy and placement tokens.

    Caller decides: discard tokens (candidate enumeration) or keep (execution).
    """
    res = EvalResult(topo=topo, feasible=True)
    rate = (lambda t: realised_rate(net.gain(wf.vehicle_id, topo.m, t), cfg, rng)) \
        if realised else (lambda t: uplink_rate(net.gain(wf.vehicle_id, topo.m, t), cfg))
    vid = wf.vehicle_id

    # ---------------- LOCAL (all z=0) --------------------------------------
    if topo.kind == KIND_LOCAL:
        pool = state.veh_pools[vid]
        ends, energy, local_c = {}, 0.0, 0.0
        for t in wf.topo:
            task = wf.tasks[t]
            f = local_speed(t in wf.crit_set, cfg)
            dur = compute_duration(task.cycles, f)                    # Eq. (7)
            ready = max([wf.arrival] + [ends[p] for p in wf.parents[t]])
            tok = pool.allocate(ready, dur)
            s0 = tok[1][0]
            res.placements.append((pool, tok))
            ends[t] = s0 + dur
            energy += e_dyn(task.cycles, f, cfg)                      # Eq. (15-16)
            local_c += task.cycles
        res.delay = max(ends.values()) - wf.arrival
        res.energy = energy
        res.local_cycles = local_c
        return res

    m = topo.m
    srv = net.servers[m]
    spool = state.srv_pools[m]

    # ---------------- SINGLE_MEC (all z=1) ----------------------------------
    if topo.kind == KIND_MEC:
        r_up = rate(wf.arrival)
        t_up = tx_time(wf.input_bits, r_up)
        if not _within_window(net, vid, m, wf.arrival, wf.arrival + t_up):   # 26a,b,d
            res.feasible = False
            res.info["fail"] = "uplink_window"
            return res
        ends, srv_e = {}, 0.0
        for t in wf.topo:
            task = wf.tasks[t]
            dur = compute_duration(task.cycles, srv.f_core_hz)
            ready = max([wf.arrival + t_up] + [ends[p] for p in wf.parents[t]])
            tok = spool.allocate(ready, dur)
            s0 = tok[1][0]
            res.placements.append((spool, tok))
            ends[t] = s0 + dur
            srv_e += e_dyn(task.cycles, srv.f_core_hz, cfg)
        t_end = max(ends.values())
        r_dn = rate(t_end)
        t_dn = tx_time(wf.output_bits, r_dn)
        if t_dn > 0 and not _within_window(net, vid, m, t_end, t_end + t_dn):
            res.feasible = False
            res.info["fail"] = "downlink_window"
            return res
        res.delay = t_end + t_dn - wf.arrival
        res.energy = e_tx(t_up, cfg) + e_rx(t_dn, cfg)                # Eq. (17-18)
        res.server_energy = srv_e
        res.server_cycles = wf.total_cycles
        res.info = {"t_up": t_up, "t_dn": t_dn}
        return res

    # ---------------- HANDOVER (z in {0,1}, one global barrier) --------------
    z = z_vector(wf, topo)                                            # Eq. (4)
    phase0 = [t for t in wf.topo if z[t] == 0]
    phase1 = [t for t in wf.topo if z[t] == 1]
    vpool = state.veh_pools[vid]
    ends, energy, local_c, srv_e = {}, 0.0, 0.0, 0.0
    for t in phase0:                          # vehicle CPU, DVFS speeds
        task = wf.tasks[t]
        f = local_speed(t in wf.crit_set, cfg)
        dur = compute_duration(task.cycles, f)
        ready = max([wf.arrival] + [ends[p] for p in wf.parents[t] if z[p] == 0])
        tok = vpool.allocate(ready, dur)
        s0 = tok[1][0]
        res.placements.append((vpool, tok))
        ends[t] = s0 + dur
        energy += e_dyn(task.cycles, f, cfg)
        local_c += task.cycles
    barrier_end = max(ends[t] for t in phase0)
    # Eq. (11): dependency transfer at the barrier (phase-0 outputs needed
    # above); the upload carries the session-state bits as well, so the
    # migration energy is charged exactly once (Eq. 18 accounting).
    xfer_bits = sum(wf.tasks[t].out_bits for t in phase0
                    if any(z[c] == 1 for c in wf.children[t]))
    xfer_bits += cfg.mig_bits                 # Eq. (25): session state migration
    r_bh = rate(barrier_end)
    t_xfer = tx_time(xfer_bits, r_bh)
    ho_t = math.ceil(barrier_end / cfg.slot_s) * cfg.slot_s + cfg.ho_signal_s   # Eq. (13)
    mig_end = ho_t + tx_time(cfg.mig_bits, rate(ho_t))                          # Eq. (25)
    dep_end = barrier_end + t_xfer            # Eq. (11) transfer completion
    ready1 = max(dep_end, mig_end)            # phase-1 waits for BOTH the
    #                                         dependency transfer AND migration
    # Eq. (26a-d): transfer window must contain barrier upload + HO instant +
    # migration + dependency transfer; separate window for the final downlink.
    if not _within_window(net, vid, m, barrier_end, ready1):
        res.feasible = False
        res.info["fail"] = "ho_window"
        return res
    for t in phase1:                          # server m, rated core speed
        task = wf.tasks[t]
        dur = compute_duration(task.cycles, srv.f_core_hz)
        ready = max([ready1] + [ends[p] for p in wf.parents[t] if z[p] == 1])
        tok = spool.allocate(ready, dur)
        s0 = tok[1][0]
        res.placements.append((spool, tok))
        ends[t] = s0 + dur
        srv_e += e_dyn(task.cycles, srv.f_core_hz, cfg)
    t_end = max(ends[t] for t in phase1)
    r_dn = rate(t_end)
    t_dn = tx_time(wf.output_bits, r_dn)
    if t_dn > 0 and not _within_window(net, vid, m, t_end, t_end + t_dn):
        res.feasible = False
        res.info["fail"] = "downlink_window"
        return res
    res.delay = t_end + t_dn - wf.arrival
    # Eq. (18): barrier upload charged ONCE (xfer_bits already includes the
    # session-state bits) + downlink receive. No separate migration term.
    energy += e_tx(t_xfer, cfg) + e_rx(t_dn, cfg)
    res.energy = energy
    res.server_energy = srv_e
    res.server_cycles = sum(wf.tasks[t].cycles for t in phase1)
    res.local_cycles = local_c
    res.info = {"barrier_end": barrier_end, "ho_t": ho_t, "mig_end": mig_end,
                "dep_end": dep_end, "t_dn": t_dn, "xfer_bits": xfer_bits}
    return res
