"""Algorithm 2: operating-point selection -> freeze -> fresh final calibration,
wrapped in the per-replication lifecycle used by all experiments.

Lifecycle (per density x replication):
  1. PILOT (cfg.pilot_episodes, extendable to cfg.pilot_max_episodes until
     the Eq. 56 context support n_min is met): run with nominal admission
     (no conformal claims); collect executed records.
  2. Fit positive per-context scales on pilot records ................ Eq. (48).
     Provisional quantile from the same pilot pool ................... Eq. (53-54).
  3. VALIDATION: one episode per grid point w in cfg.weight_grid, decisions
     made with (scales, provisional q); utility = deadline-hit rate
     - 0.3 * mean normalised energy. Pick w*, FREEZE the operating point.
  4. FRESH FINAL CALIBRATION: quantile refit on validation records only
     (disjoint from the pilot pool that produced the scales) ....... Eq. (53-54).
     Fallback to the pilot quantile when the validation pool is too small
     for the order statistic to exist (n_val < (1-alpha)/alpha; 39 records
     at alpha = 0.025) -- disclosed; support counts unchanged from Eq. 48.
  5. TEST (cfg.test_episodes): frozen (scales, q, w*); records feed metrics.

Ablations run the identical lifecycle with one switch off, so every policy
change triggers its own recalibration (paper protocol, §V-B).
"""
from dataclasses import dataclass, field
import math
import numpy as np

from ..config import SystemConfig
from ..core.network import Network
from ..core.evaluate import EpisodeState
from .conformal import ConformalModel, Record
from .two_timescale import TwoTimescaleController
from .policy import SACRAPolicy, Decision, execute_admitted


@dataclass
class LifecycleResult:
    test_records: list = field(default_factory=list)
    val_records: list = field(default_factory=list)
    decisions_test: list = field(default_factory=list)
    decisions_all: list = field(default_factory=list)
    w_star: float = 0.5
    n_pilot: int = 0
    n_pilot_eps: int = 0
    n_val: int = 0
    q_final: float = math.inf
    q_prov: float = math.inf
    q_source: str = "none"
    scales: dict = field(default_factory=dict)
    calibrate_ms: float = 0.0
    decide_ms_mean: float = 0.0
    tt_lease_cost: float = 0.0
    n_replay_fail: int = 0


def _run_episode(policy, arrivals, net, cfg, state, tt, ctx, rng,
                 records=None, decisions=None):
    """Run one decision slot-stream episode; arrivals sorted by time.

    Slow-timescale cadence (Eq. 60): the reservation EMA fires every
    cfg.slow_period decision slots -- i.e. horizon_slots / slow_period
    windows per episode (3 windows per 24-slot episode at the default
    configuration) -- each time over the cycles executed within that
    window, in the same unit as the reservation (cycles per slow window).
    """
    recs, decs, n_fail = [], [], 0
    win_len_s = max(cfg.slot_s * cfg.slow_period, 1e-9)
    horizon_wins = max(1, int(math.ceil(cfg.horizon_slots * cfg.slot_s
                                        / win_len_s)))
    closed = 0

    def _close_window():
        if tt is not None:
            tt.slow_update(dict(state.executed_cycles))
            for m in state.executed_cycles:
                state.executed_cycles[m] = 0.0

    for wf in sorted(arrivals, key=lambda w: w.arrival):
        # close every slow window that fully elapsed before this arrival
        while closed < min(horizon_wins - 1, int(wf.arrival / win_len_s)):
            _close_window()
            closed += 1
        dec = policy.decide(wf, net, state, ctx)
        decs.append(dec)
        if dec.admitted and dec.topo is not None:
            r = execute_admitted(wf, dec, net, state, cfg, rng, ctx)
            if r is None:
                n_fail += 1
            else:
                recs.append(r)
    # close the remaining windows of the episode horizon
    while closed < horizon_wins:
        _close_window()
        closed += 1
    if records is not None:
        records.extend(recs)
    if decisions is not None:
        decisions.extend(decs)
    return recs, n_fail


def run_lifecycle(cfg: SystemConfig, net: Network,
                  episode_arrivals: list, ctx: int, seed: int,
                  use_pareto: bool = True, allow_handover: bool = True,
                  use_tt: bool = True, use_conformal: bool = True,
                  sampler=None) -> LifecycleResult:
    """Full Algorithm-2 lifecycle. episode_arrivals: list of per-episode
    workflow lists; length must be >= pilot+grid+test episode counts.

    Pilot extension (Algorithm 2 instantiation): the pilot phase repeats
    episodes -- drawn from `sampler` with a derived seed when provided --
    until the Eq. 56 context-support requirement (n_min records in this
    context) is met, capped at cfg.pilot_max_episodes.  Without enough
    pilot support the calibrated admission test could never fire
    (Corollary 1 guard), so extension is required for the lifecycle to be
    functional in sparse/large-workload regimes.  Extra pilot episodes do
    not touch the shared val/test episode streams (paired design kept)."""
    rng = np.random.default_rng(seed)
    res = LifecycleResult()
    tt = TwoTimescaleController(net.servers, cfg) if use_tt else None
    n_p, n_v, n_t = cfg.pilot_episodes, cfg.val_episodes, cfg.test_episodes
    ep_pilot = episode_arrivals[:n_p]
    ep_val = episode_arrivals[n_p:n_p + len(cfg.weight_grid)]
    ep_test = episode_arrivals[n_p + len(cfg.weight_grid):
                               n_p + len(cfg.weight_grid) + n_t]

    # ---- 1. pilot: nominal admission, collect residuals --------------------
    policy0 = SACRAPolicy(cfg, cf=None, tt=tt, use_pareto=use_pareto,
                          allow_handover=allow_handover, use_tt=use_tt,
                          use_conformal=False)
    pilot_records = []
    n_eps_used = 0
    for eps in ep_pilot:
        _run_episode(policy0, eps, net, cfg, EpisodeState.create(cfg, net),
                     tt, ctx, rng, records=pilot_records, decisions=res.decisions_all)
        n_eps_used += 1
    # pilot extension until Eq. 56 context support (capped); extra episodes
    # are sampled from the SAME pool with a derived rng (reproducible) and
    # never overlap the shared val/test streams
    rng_ext = np.random.default_rng(seed + 8191)
    while (n_eps_used < cfg.pilot_max_episodes
           and len(pilot_records) < cfg.n_min_context):
        if sampler is not None:
            eps = sampler.sample_episode(ctx, rng_ext)
        else:                       # unit-test fallback: reuse last pilot
            eps = ep_pilot[-1] if ep_pilot else []
        if not eps:
            break                   # pool exhausted: nothing more to draw
        _run_episode(policy0, eps, net, cfg, EpisodeState.create(cfg, net),
                     tt, ctx, rng, records=pilot_records,
                     decisions=res.decisions_all)
        n_eps_used += 1
    res.n_pilot = len(pilot_records)
    res.n_pilot_eps = n_eps_used

    # ---- 2. scales (48) + provisional quantile (53-54) ----------------------
    t0 = perf_counter_ms()
    cf = ConformalModel.fit_scales(pilot_records, cfg.alpha, cfg.n_min_context,
                                   cfg.s_min_time, cfg.s_min_energy)
    cf.fit_quantile(pilot_records)          # provisional, pilot-only
    res.q_prov = cf.q
    res.scales = dict(cf.scales)

    # ---- 3. validation: one episode per grid point, pick w* -----------------
    grid_util = {}
    val_records = []
    for gi, w in enumerate(cfg.weight_grid):
        pol_w = SACRAPolicy(cfg, cf=cf, tt=tt, w_delay=w,
                            use_pareto=use_pareto, allow_handover=allow_handover,
                            use_tt=use_tt, use_conformal=True)
        ep = ep_val[gi % len(ep_val)] if ep_val else []
        recs_w, _ = _run_episode(pol_w, ep, net, cfg,
                                 EpisodeState.create(cfg, net), tt, ctx, rng)
        if recs_w:
            hit = float(np.mean([1.0 if r.t_real <= r.deadline else 0.0
                                 for r in recs_w]))
            en = float(np.mean([r.e_real / max(cfg.battery_usable_j, 1e-9)
                                for r in recs_w]))
            grid_util[w] = hit - 0.3 * en
            val_records.extend(recs_w)
        else:
            grid_util[w] = -1.0
    res.w_star = max(cfg.weight_grid, key=lambda w: (grid_util[w], -w)) \
        if grid_util else 0.5
    res.n_val = len(val_records)

    # ---- 4. fresh final calibration on validation pool ----------------------
    # The fresh split is only usable if the Eq. (53) order statistic EXISTS
    # on the validation pool (n >= (1-alpha)/alpha, i.e. 39 records at
    # alpha = 0.025); otherwise fall back to the pilot quantile (disclosed;
    # the pilot extension in step 1 guarantees pilot support >= n_min >= 39).
    n_need = ConformalModel.min_records_for_quantile(cfg.alpha)
    if res.n_val >= n_need:
        cf.fit_quantile(val_records)         # fresh split, disjoint from pilot
        res.q_source = "val"
    else:
        cf.fit_quantile(pilot_records)       # disclosed fallback
        res.q_source = "pilot_fallback"
    res.q_final = cf.q
    res.calibrate_ms = perf_counter_ms() - t0

    # ---- 5. test with frozen (scales, q, w*) --------------------------------
    policy = SACRAPolicy(cfg, cf=cf if use_conformal else None, tt=tt,
                         w_delay=res.w_star, use_pareto=use_pareto,
                         allow_handover=allow_handover,
                         use_tt=use_tt, use_conformal=use_conformal)
    for eps in ep_test:
        recs_ep, n_fail_ep = _run_episode(policy, eps, net, cfg,
                                          EpisodeState.create(cfg, net),
                                          tt, ctx, rng,
                                          records=res.test_records,
                                          decisions=res.decisions_test)
        # realised replay failures among the MEASURED (test) arrivals:
        # admitted but the fading replay became infeasible -- these count
        # as admitted-but-failed in the metrics contract
        res.n_replay_fail += n_fail_ep
    res.decisions_all.extend(res.decisions_test)
    if res.decisions_all:
        res.decide_ms_mean = float(np.mean([d.decide_ms
                                            for d in res.decisions_all]))
    if tt is not None:
        res.tt_lease_cost = tt.lease_cost
    return res


def perf_counter_ms() -> float:
    from time import perf_counter
    return perf_counter() * 1e3
