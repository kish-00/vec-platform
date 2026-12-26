"""Experiment runner: density sweep x stochastic repetitions x all methods.

Protocol (fixed for every method -- fair comparison):
  - densities 30/60/90/120/150 vehicles, 30 stochastic repetitions;
  - PAIRED STREAMS: the arrival-stream seed derives from (GLOBAL_SEED,
    density, rep) ONLY, so every method at a (density, rep) cell receives
    the IDENTICAL episode arrival lists AND the identical network instance
    (mobility / contact windows); the method-name hash offsets only the
    method's own policy/learner/replay generator;
  - lifecycle per rep: 4 pilot + 3 validation (one per grid point) + 6 test
    episodes; metrics computed on TEST episodes only;
  - baselines: 7 training episodes, then the same 6 measured episodes
    (learning stays online; disclosed adaptation protocol); only TEST-phase
    replay failures enter the metrics;
  - context x = density (discretised); n_min = 50 pilot samples required.
"""
import ast
import json
import os
import time
import zlib
from dataclasses import dataclass
import numpy as np

from ..config import SystemConfig, GLOBAL_SEED
from ..core.network import Network
from ..data.ingest import EpisodeSampler
from ..select.calibration import run_lifecycle
from ..baselines.registry import (make_baseline_harness, BASELINE_METHODS,
                                  ABLATION_FLAGS)
from .metrics import cell_metrics, aggregate_reps


def _n_episodes(cfg: SystemConfig) -> int:
    return cfg.pilot_episodes + len(cfg.weight_grid) + cfg.test_episodes


def _cell_seeds(method: str, density: int, rep: int) -> tuple:
    """Paired-stream seed protocol.

    Returns (stream_seed, method_seed):
      stream_seed : (GLOBAL_SEED + 1000*density + 100000*rep) mod 2^31 --
          drives the episode sampler AND the network instance, so every
          method at the same (density, rep) sees the identical arrival
          streams and contact geometry;
      method_seed : stream_seed + crc32(method) mod 977 -- drives ONLY the
          method's own policy / learner / replay generator (its internal
          stochasticity), never the shared streams.
    """
    stream = (GLOBAL_SEED + 1000 * density + 100000 * rep) % (2**31)
    method_seed = (stream + zlib.crc32(method.encode("utf-8")) % 977) % (2**31)
    return stream, method_seed


def run_cell(method: str, density: int, rep: int, sampler: EpisodeSampler,
             cfg: SystemConfig, speed_pool=None) -> dict:
    stream_seed, m_seed = _cell_seeds(method, density, rep)
    rng = np.random.default_rng(stream_seed)             # shared stream
    net = Network(cfg, density, np.random.default_rng(stream_seed + 1),
                  cfg.horizon_slots, speed_pool=speed_pool)
    n_ep = _n_episodes(cfg)
    episodes = [sampler.sample_episode(density, rng) for _ in range(n_ep)]
    ctx = density
    if method == "SACRA-PF":
        out = run_lifecycle(cfg, net, episodes, ctx, m_seed,
                            sampler=sampler)
        recs, decs = out.test_records, out.decisions_test
        n_arr = sum(len(e) for e in episodes[-cfg.test_episodes:])
        # replay failures among TEST arrivals: admitted but the realised
        # replay became infeasible under fading (execute_admitted -> None)
        fails = int(out.n_replay_fail)
        cal_s = out.calibrate_ms / 1e3
        dms = out.decide_ms_mean
        extra = {"w_star": out.w_star, "q_final": out.q_final,
                 "n_pilot": out.n_pilot, "n_val": out.n_val}
        rec_dump = [(r.ctx, r.t_hat, r.e_hat, r.t_real, r.e_real,
                     r.deadline, r.t_bound, r.e_bound) for r in recs]
    elif method in ABLATION_FLAGS:
        out = run_lifecycle(cfg, net, episodes, ctx, m_seed,
                            sampler=sampler,
                            **ABLATION_FLAGS[method])
        recs, decs = out.test_records, out.decisions_test
        n_arr = sum(len(e) for e in episodes[-cfg.test_episodes:])
        fails = int(out.n_replay_fail)
        cal_s = out.calibrate_ms / 1e3
        dms = out.decide_ms_mean
        extra = {"w_star": out.w_star, "q_final": out.q_final}
        rec_dump = [(r.ctx, r.t_hat, r.e_hat, r.t_real, r.e_real,
                     r.deadline, r.t_bound, r.e_bound) for r in recs]
    else:                                        # baseline adaptation
        harness = make_baseline_harness(method, cfg, net, seed=m_seed)
        recs, decs = [], []
        for ep in episodes[:cfg.pilot_episodes + len(cfg.weight_grid)]:
            # training phase: learning only; its replay failures do NOT
            # enter the measured metrics (metrics cover TEST episodes)
            harness.run_episode(ep, _state(cfg, net), ctx, learn=True)
        fails = 0
        rec_dump = []
        for ep in episodes[-cfg.test_episodes:]:
            st = _state(cfg, net)
            recs_ep = []
            decs_ep = []
            fails += harness.run_episode(ep, st, ctx, learn=True,
                                         records=recs_ep, decisions=decs_ep)
            recs.extend(recs_ep)
            decs.extend(decs_ep)
            rec_dump.extend((r.ctx, r.t_hat, r.e_hat, r.t_real, r.e_real,
                             r.deadline, r.t_bound, r.e_bound)
                            for r in recs_ep)
        n_arr = sum(len(e) for e in episodes[-cfg.test_episodes:])
        cal_s = 0.0
        dms = float(np.mean([d.decide_ms for d in decs])) if decs else 0.0
        extra = {}
    # fails = realised replay failures among the measured (test) arrivals,
    # counted as admitted-but-failed for every method (metrics contract):
    m = cell_metrics(recs, n_arr, fails, dms, cal_s)
    m.update(extra)
    m["_rec_dump"] = rec_dump
    return m


def _state(cfg, net):
    from ..core.evaluate import EpisodeState
    return EpisodeState.create(cfg, net)


_W = {}          # per-worker cache: cfg, sampler, speed_pool


def _worker_init(cfg, ds_root, speed_pool=None):
    from ..data.schema import validate_dir
    _W["cfg"] = cfg
    _W["sampler"] = EpisodeSampler(validate_dir(ds_root), cfg)
    _W["speed_pool"] = speed_pool


def _cell_job(job):
    """One (method, density, rep) cell. Deterministic: cell seed depends only
    on (method, density, rep), so parallel execution == serial execution."""
    method, density, rep = job
    m = run_cell(method, density, rep, _W["sampler"], _W["cfg"],
                 speed_pool=_W["speed_pool"])
    dump = m.pop("_rec_dump", None)
    return (method, density, rep, m, dump)


def _speed_pool_from_meta(ds_root: str):
    """Real datasets may ship empirical per-vehicle speeds
    (meta.json 'speed_pool_mps'); reference dataset has none."""
    import json as _json
    p = os.path.join(ds_root, "meta.json")
    if os.path.exists(p):
        meta = _json.load(open(p))
        return meta.get("speed_pool_mps")
    return None


def run_suite(methods, densities, reps, cfg: SystemConfig, ds_root: str,
              out_dir: str, save_records_for: str = "SACRA-PF",
              workers: int = 1, resume: bool = False):
    speed_pool = _speed_pool_from_meta(ds_root)
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    ckpt_path = os.path.join(out_dir, "checkpoint.json")
    ckpt = {"cells": {}}
    if resume and os.path.exists(ckpt_path):
        ckpt = json.load(open(ckpt_path))
    jobs = [(m, d, r) for m in methods for d in densities for r in range(reps)
            if str([m, d, r]) not in ckpt["cells"]]
    results = {}
    # reload completed cells from checkpoint (literal_eval: never execute
    # checkpoint content -- tamper-safe key parsing)
    for k, v in ckpt["cells"].items():
        m, d, r = ast.literal_eval(k)
        results.setdefault((m, d), {})[r] = v["metrics"]
        if v.get("dump"):
            dumps_local = ckpt.setdefault("dumps", {})
            dumps_local.setdefault(f"{m}|{d}", [])
    dumps = {}
    for key, rows in ckpt.get("dumps", {}).items():
        m, d = key.split("|")
        dumps[(m, int(d))] = list(rows)
    ckpt_every_s = 20.0          # throttle: full-ckpt rewrite is O(size)
    last_ck = [time.perf_counter()]

    def _maybe_ckpt(force=False):
        now = time.perf_counter()
        if force or now - last_ck[0] >= ckpt_every_s:
            _ckpt_write(ckpt_path, ckpt)
            last_ck[0] = now

    if workers <= 1:
        _worker_init(cfg, ds_root, speed_pool)
        # serial path handles jobs directly (single pass, with checkpoints)
        for job in jobs:
            mtd, d, r, m, dump = _cell_job(job)
            results.setdefault((mtd, d), {})[r] = m
            ckpt["cells"][str([mtd, d, r])] = {"metrics": m}
            if mtd == save_records_for and dump:
                dumps.setdefault((mtd, d), []).extend(dump)
                ckpt.setdefault("dumps", {}).setdefault(f"{mtd}|{d}",
                                                        []).extend(dump)
            _maybe_ckpt()
            print(f"[cell] {mtd:22s} d={d:3d} rep={r:2d} Rsvc={m['R_service']:.3f}",
                  flush=True)
        _maybe_ckpt(force=True)
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(
                processes=workers, initializer=_worker_init,
                initargs=(cfg, ds_root, speed_pool)) as pool:
            for mtd, d, r, m, dump in pool.imap_unordered(
                    _cell_job, jobs, chunksize=1):
                results.setdefault((mtd, d), {})[r] = m
                ckpt["cells"][str([mtd, d, r])] = {"metrics": m}
                if mtd == save_records_for and dump:
                    dumps.setdefault((mtd, d), []).extend(dump)
                    ckpt.setdefault("dumps", {})                        .setdefault(f"{mtd}|{d}", []).extend(dump)
                _maybe_ckpt()
                print(f"[cell] {mtd:22s} d={d:3d} rep={r:2d} Rsvc={m['R_service']:.3f}",
                      flush=True)
        _maybe_ckpt(force=True)
    summary_rows = []
    for method in methods:
        for density in densities:
            per = results.get((method, density), {})
            per_rep = [per[r] for r in sorted(per)]
            if not per_rep:
                continue
            agg = aggregate_reps(per_rep)
            agg.update({"method": method, "density": density})
            summary_rows.append(agg)
            print(f"[done] {method:22s} d={density:3d} "
                  f"Rsvc={agg['R_service']:.3f} cov={agg.get('coverage', float('nan')):.4f} "
                  f"Radm={agg['R_adm']:.3f} dec={agg['decide_ms']:.2f}ms",
                  flush=True)
            if (method, density) in dumps:
                np.save(os.path.join(out_dir, "raw",
                                     f"records_{method}_{density}.npy"),
                        np.array(dumps[(method, density)], dtype=float))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary_rows, f, indent=1, default=float)
    _write_summary_csv(summary_rows, os.path.join(out_dir, "summary.csv"))
    return summary_rows


def _ckpt_write(path, ckpt):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ckpt, f, default=float)
    os.replace(tmp, path)


def _write_summary_csv(rows, path):
    import csv
    if not rows:
        return
    cols = ["method", "density", "n_reps", "arrivals_total", "admitted_total",
            "R_adm", "R_succ", "R_service", "R_miss", "coverage",
            "coverage_pooled", "mean_delay", "mean_energy", "decide_ms",
            "calibrate_s", "w_star", "q_final", "n_pilot", "n_val",
            "replay_fail"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (f"{r[c]:.6f}" if isinstance(r.get(c), float)
                            else r.get(c, "")) for c in cols})
