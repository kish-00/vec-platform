"""CP-RBD scheduling x SACRA-PF-style conformal admission bridge (Option A).

Runs CP-RBD's algorithms on the real-data scenario cell by cell, records
per-DAG (prediction, realisation, deadline) tuples, then evaluates three
admission policies offline on identical records:

  none    always execute the algorithm's placement (baseline, R_adm = 1)
  gauss   CP-RBD Eq. (29) chance constraint mu + beta*sigma <= deadline
  confDR  split-conformal certified deadline-risk bound T+ <= deadline
          (shared.conformal, delay-only variant of SACRA-PF Eq. 48-56)

Rejected DAGs fall back to all-local execution. Only test-split DAGs enter the
metrics; calibration DAGs are never scored (split-conformal protocol).
"""
from __future__ import annotations

import copy
import math
import sys
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
_CP_RBD_SRC = _REPO / "packages" / "cp-rbd" / "src"
for _p in (str(_REPO), str(_CP_RBD_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared.conformal import ConformalDR, GaussianDR, Record  # noqa: E402

# cp-rbd modules (flat layout: sys.path carries src)
from config import SimConfig, ALGORITHMS  # noqa: E402
from baselines import BASELINE_FUNCS, reset_dqn_agent, reset_td3_agent  # noqa: E402
from optimizer import cp_rbd_optimize  # noqa: E402
from resource_manager import (  # noqa: E402
    fleet_load_imbalance, estimate_reliability, compute_makespan,
    compute_service_times,
)
from real_data_loader import load_real_scenario, build_real_dags_for_fleet  # noqa: E402
from task import Solution  # noqa: E402

AVN_CSV = _CP_RBD_SRC.parent / "data" / "AVN_tasks_dataset_500_vehicles.csv"
EV_XLSX = _CP_RBD_SRC.parent / "data" / "ev_traffic_data_100000_vehicles_.xlsx"

_SCEN_CACHE: Dict[Tuple[int, int], tuple] = {}


def _scenario(V: int, seed: int):
    key = (int(V), int(seed))
    if key not in _SCEN_CACHE:
        cfg, vehicles, mec, avn = load_real_scenario(
            str(AVN_CSV), str(EV_XLSX), n_vehicles=int(V), n_rsus=10,
            seed=int(seed))
        _SCEN_CACHE[key] = (cfg, vehicles, mec, avn)
    return _SCEN_CACHE[key]


def _fresh_channel_row(env, v_idx: int, rng: np.random.Generator) -> np.ndarray:
    """One fresh (R,) channel realisation for vehicle v_idx (shadow re-draw)."""
    from environment import (REFERENCE_DISTANCE_M, REFERENCE_PATHLOSS_DB,
                             PATH_LOSS_EXPONENT, SHADOWING_STD_DB)
    veh = env.vehicles[v_idx]
    R = len(env.mec_servers)
    row = np.zeros(R)
    for s in env.mec_servers:
        d = max(float(np.linalg.norm(veh.pos - s.pos)), REFERENCE_DISTANCE_M)
        pl_db = (REFERENCE_PATHLOSS_DB
                 + 10.0 * PATH_LOSS_EXPONENT * np.log10(d / REFERENCE_DISTANCE_M)
                 + rng.normal(0, SHADOWING_STD_DB))
        row[s.sid] = 10.0 ** (-pl_db / 10.0)
    return row


class RealDataEnvironmentShim:
    """Lightweight env wrapper (same delegation as run_with_real_data)."""

    def __init__(self, cfg: SimConfig, vehicles, mec_servers):
        from environment import Environment
        self.cfg = cfg
        self.vehicles = vehicles
        self.mec_servers = mec_servers
        self.t = 0
        self._inner = Environment(cfg)
        self._inner.vehicles = vehicles
        self._inner.mec_servers = mec_servers
        self._inner.rng = cfg.rng(offset=1000)

    def step(self):
        cfg = self.cfg
        for v in self.vehicles:
            if self._inner.rng.random() < 0.1:
                v.heading = self._inner.rng.choice(
                    [0, np.pi / 2, np.pi, -np.pi / 2])
            v.move(cfg.dt_s, (cfg.area_width_m, cfg.area_height_m))
        self.t += 1

    def channel_gains(self):
        return self._inner.channel_gains()

    def connectivity_matrix(self):
        return self._inner.connectivity_matrix()

    def sample_channel_gains(self, n):
        return self._inner.sample_channel_gains(n)


def _local_solution(dag, vehicle, mec_servers, H_v, noise, cfg) -> Solution:
    from baselines import _make_solution, _finalize
    sol = _make_solution(dag, np.zeros(dag.N, dtype=int))
    return _finalize(sol, dag, vehicle, mec_servers, H_v,
                     np.zeros((1, len(mec_servers))), noise, cfg)


def _realized_energy(sol: Solution, dag, vehicle, mec_servers,
                     row_fresh: np.ndarray, noise: float,
                     cfg) -> float:
    """Recompute per-DAG energy under the fresh channel realisation.

    Replays the same placement/resources with the realised uplink rates
    (SACRA-PF realised-replay semantics) on a copy so ``sol`` is untouched.
    """
    from dataclasses import replace
    copy_sol = replace(sol, energy=0.0)
    compute_service_times(copy_sol, dag, vehicle, mec_servers, row_fresh,
                          noise, cfg.kappa_vehicle, cfg.kappa_mec)
    return float(copy_sol.energy)


# ---------------------------------------------------------------------------
# Cell runner
# ---------------------------------------------------------------------------
def run_cprbd_cell(algo: str, V: int, rep: int, seed: int,
                   n_slots: int = 4, n_rsus: int = 10) -> Dict[str, object]:
    """One (algo, V, rep) cell -> per-DAG records + per-policy metrics.

    Split-conformal protocol: even-index DAGs (across slots) are calibration,
    odd-index DAGs are test. Only test DAGs are scored by the policies.

    The scenario cache (``_scenario``) returns shared Vehicle objects; we
    deep-copy them here so each algorithm cell starts from identical initial
    positions. Without this, ``RealDataEnvironmentShim.step()`` mutates the
    cached vehicles in place (``task.py:move``) and later algorithms in the
    same process see drifted positions, breaking the paired-cell assumption.
    """
    cfg0, vehicles, mec_servers, avn_df = _scenario(V, seed)
    vehicles = copy.deepcopy(vehicles)
    cfg = SimConfig(**{**cfg0.to_dict(), "V": int(V), "R": int(n_rsus),
                       "seed": int(seed)})
    noise = cfg.noise_mw
    env = RealDataEnvironmentShim(cfg, vehicles, mec_servers)
    mseed = int(seed) + zlib.crc32(algo.encode()) % 977
    np.random.seed(mseed)  # DQN/TD3 exploration draws use the global RNG
    if algo == "DQN":
        reset_dqn_agent(cfg.R, seed=mseed)
    elif algo == "TD3":
        reset_td3_agent(cfg.R, seed=mseed)
    rng_slot = np.random.default_rng(int(seed) + 13 * rep
                                      + zlib.crc32(algo.encode()) % 977)
    rng_fresh = np.random.default_rng(int(seed) + 999)

    records: List[dict] = []
    idx = 0
    for slot in range(n_slots):
        dags = build_real_dags_for_fleet(avn_df, vehicles, cfg, slot=slot)
        H = env.channel_gains()
        A = env.connectivity_matrix()
        H_samples = env.sample_channel_gains(cfg.n_channel_samples)
        if algo == "CP-RBD":
            sols = cp_rbd_optimize(dags, vehicles, mec_servers, H, A,
                                   H_samples, cfg)
        elif algo == "Random":
            sols = BASELINE_FUNCS[algo](dags, vehicles, mec_servers, H, A,
                                        H_samples, cfg, rng=rng_slot)
        else:
            sols = BASELINE_FUNCS[algo](dags, vehicles, mec_servers, H, A,
                                        H_samples, cfg)
        for v, dag in enumerate(dags):
            sol = sols[v]
            row_fresh = _fresh_channel_row(env, v, rng_fresh)
            t_real = estimate_reliability(sol, dag, vehicles[v], mec_servers,
                                          row_fresh.reshape(1, len(mec_servers)),
                                          noise, cfg)[0]
            loc = _local_solution(dag, vehicles[v], mec_servers, H[v], noise,
                                  cfg)
            e_real = _realized_energy(sol, dag, vehicles[v], mec_servers,
                                      row_fresh, noise, cfg)
            records.append({
                "idx": idx, "slot": slot, "v": v, "ctx": 0,
                "t_hat": float(sol.makespan_mean),
                "mu": float(sol.makespan_mean),
                "sigma": float(math.sqrt(max(sol.makespan_var, 0.0))),
                "t_real": float(t_real),
                "deadline": float(dag.T_max),
                "energy_algo": float(sol.energy),
                "e_real": float(e_real),
                "mk_local": float(loc.makespan_mean),
                "energy_local": float(loc.energy),
            })
            idx += 1
        env.step()
    return {"algo": algo, "V": int(V), "rep": int(rep), "seed": int(seed),
            "records": records}


# ---------------------------------------------------------------------------
# Offline policy evaluation on identical records
# ---------------------------------------------------------------------------
def _executed(rec: dict, admitted: bool) -> Tuple[float, float]:
    """Return (executed realised makespan, executed energy) for one DAG.

    Costs are like-for-like realised quantities on both branches: the
    conformal record's ``t_real``/``e_real`` when admitted, and the recorded
    local-fallback values when rejected (the DAG runs locally). The predicted
    ``mk_local``/``energy_local`` are deliberately not used here.
    """
    if admitted:
        return float(rec["t_real"]), float(rec["e_real"])
    return float(rec["mk_local"]), float(rec["energy_local"])


def evaluate_policies(cell: Dict[str, object], alpha: float = 0.05,
                      n_min: int = 30, s_min: float = 1e-6,
                      beta: float = 1.645) -> Dict[str, Dict[str, float]]:
    """Evaluate none/gauss/confDR on the cell's test-split records."""
    recs = cell["records"]
    cal = [r for r in recs if r["idx"] % 2 == 0]
    test = [r for r in recs if r["idx"] % 2 == 1]
    out: Dict[str, Dict[str, float]] = {}

    cal_records = [Record(ctx=r["ctx"], t_hat=r["t_hat"], t_real=r["t_real"],
                          deadline=r["deadline"], mu=r["mu"], sigma=r["sigma"])
                   for r in cal]
    test_records = [Record(ctx=r["ctx"], t_hat=r["t_hat"], t_real=r["t_real"],
                           deadline=r["deadline"], mu=r["mu"], sigma=r["sigma"])
                    for r in test]

    # ---- policy none ----
    n = len(test)
    hits_none = sum(1 for r in test_records if r.t_real <= r.deadline)
    out["none"] = {"R_adm": 1.0, "R_service": hits_none / n if n else float("nan"),
                   "R_miss": 1.0 - hits_none / n if n else float("nan"),
                   "offered": float(n)}

    # ---- policy gauss ----
    g = GaussianDR(beta=beta)
    adm_g = [g.admit(r.mu, r.sigma, r.deadline)[0] for r in test_records]
    hits_g = sum(1 for r, a in zip(test_records, adm_g) if a and r.t_real <= r.deadline)
    n_adm_g = sum(1 for a in adm_g if a)
    out["gauss"] = {
        "R_adm": n_adm_g / n if n else float("nan"),
        "R_service": hits_g / n_adm_g if n_adm_g else float("nan"),
        "R_miss": 1.0 - hits_g / n_adm_g if n_adm_g else float("nan"),
        "offered": float(n),
        "n_admitted": float(n_adm_g),
        "cov_bound_gauss": (sum(1 for r, a in zip(test_records, adm_g)
                               if a and r.t_real <= g.bound(r.mu, r.sigma))
                            / n_adm_g) if n_adm_g else float("nan"),
    }

    # ---- policy confDR ----
    # scales and quantile are fitted on disjoint calibration sub-pools
    # (fit_split) so calibration scores stay exchangeable with test scores.
    caldr = ConformalDR.fit_split(cal_records, alpha=alpha, n_min=n_min,
                                  s_min=s_min)
    adm_c = []
    bounds_c = []
    for r in test_records:
        ok, info = caldr.admit(r.ctx, r.t_hat, r.deadline)
        adm_c.append(ok)
        bounds_c.append((info.get("t_bound", math.inf), ok))
    hits_c = sum(1 for r, a in zip(test_records, adm_c)
                 if a and r.t_real <= r.deadline)
    n_adm_c = sum(1 for a in adm_c if a)
    out["confDR"] = {
        "R_adm": n_adm_c / n if n else float("nan"),
        "R_service": hits_c / n_adm_c if n_adm_c else float("nan"),
        "R_miss": 1.0 - hits_c / n_adm_c if n_adm_c else float("nan"),
        "offered": float(n),
        "n_admitted": float(n_adm_c),
        "q_finite": float(math.isfinite(caldr.q)),
        "n_cal": float(caldr.n_cal),
    }
    diag = _diagnostics(test_records, bounds_c)
    out["confDR"].update({f"diag_{k}": v for k, v in diag.items()})

    # executed-cost means over all test DAGs (fallback local when rejected)
    flags = {"none": [True] * len(test_records), "gauss": adm_g,
             "confDR": adm_c}
    for pol, fl in flags.items():
        ds, es = [], []
        for rec, r, a in zip(test, test_records, fl):
            t_exec, e_exec = _executed(rec, a)
            ds.append(t_exec)
            es.append(e_exec)
        out[pol]["j_d_mean"] = float(np.mean(ds)) if ds else float("nan")
        out[pol]["j_e_mean"] = float(np.mean(es)) if es else float("nan")
    return out


def _diagnostics(test_records, bounds_c) -> Dict[str, float]:
    from shared.conformal import empirical_miss_rate
    d = empirical_miss_rate(test_records, bounds_c)
    return {k: (float(v) if v == v else float("nan")) for k, v in d.items()}
