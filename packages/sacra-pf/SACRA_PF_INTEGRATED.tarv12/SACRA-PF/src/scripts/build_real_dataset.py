"""Build the REAL-dataset variant (data/real) from two public data sources.

Sources (both directly citable, no synthetic structure anywhere):
  WORKLOAD : WfCommons "WfInstances" v1.5 -- real execution traces of
             scientific-workflow systems (Pegasus, Nextflow, Makeflow),
             Zenodo DOI 10.5281/zenodo.12510982.
  MOBILITY : Porto Taxi Service Trajectory (ECML/PKDD 2015 Kaggle/UCI
             challenge release, UCI ML Repository id 339) -- 442 taxis,
             GPS pings every 15 s, 18 months (train.csv used).

Conversion contract (fully documented in PROVENANCE.md, emitted next to
the tables):
  C1 cycles[i]      = runtimeInSeconds[i] x REF_CPU_HZ (2.0e9) -- real
                      measured per-task runtimes mapped to CPU cycles.
  C2 in_bits[i]     = sum(sizes of the task's real input files) x 8
    out_bits[i]     = sum(sizes of the task's real output files) x 8
  C3 time-normalisation: a real DAG's critical path is typically minutes,
      far outside the paper's edge-computing regime (second-scale
      deadlines).  Each instance is scaled by gamma =
      target_cp_s / raw_cp_s where target_cp_s is drawn from the REFERENCE
      dataset's empirical critical-path distribution (quantile-preserving
      envelope match).  Bits are scaled by the SAME gamma, preserving the
      measured compute:communication ratio of every task.
  C4 arrivals       = per-vehicle Poisson process over the pool horizon,
                      topped up uniformly to n_dags -- IDENTICAL procedure
                      to the synthetic reference generator (fresh seed).
  C5 deadline_s     = slack x cp_estimate, slack ~ U(0.9, 1.3) -- the
                      paper's rule (sacra.core.dag.deadline_from_slack)
                      applied to the NORMALISED real DAG.
  C6 mobility.csv   = real trajectories: 15 s GPS pings -> 1 s slot grid
                      via linear interpolation; x_m is cumulative arclength
                      along the real path (m); speed_mps is the haversine
                      segment speed interpolated to slot times, clipped to
                      [0, 40] m/s.
  C7 runtime wiring: the experiment network draws per-vehicle speeds from
                      the empirical per-vehicle mean speeds of C6 (see
                      Network.speed_pool), keeping the paper's
                      constant-speed ring abstraction with REAL speed
                      statistics.

Usage:
  python scripts/build_real_dataset.py \
      [--wf-root data/raw/wfcommons-WfInstances-1fd7393] \
      [--train-csv data/raw/train.csv] [--out data/real] \
      [--ref data/reference] [--n-dags 2000]
"""
import argparse
import csv
import io
import json
import math
import os
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sacra.config import DEFAULT, GLOBAL_SEED
from sacra.core.dag import deadline_from_slack
from sacra.data.schema import COLUMNS, SCHEMA_VERSION, validate_dir

def _find_root():
    """Walk up to the directory holding data/reference (works for the repo
    layout scripts/ at root AND the packaged layout src/scripts/)."""
    p = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        p = os.path.dirname(p)
        if os.path.exists(os.path.join(p, "data", "reference", "dags.csv")):
            return p
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


ROOT = _find_root()
N_VEHICLES = 150
POOL_HORIZON_S = 60.0
MOBILITY_SLOTS = 25
REF_CPU_HZ = 2.0e9          # C1: reference CPU mapping for measured runtimes
MIN_CYCLES = 2.0e6          # C1b: floor = 1 ms at REF_CPU_HZ (some traces
                            # measure sub-ms tasks as exactly 0 s; the
                            # model requires cycles > 0, so floor them)
MIN_TASKS, MAX_TASKS = 10, 60
MIN_PINGS = 8               # >= 105 s of GPS coverage per trajectory
WANT_TAXIS = 220            # candidates to scan for before choosing 150
SEED = GLOBAL_SEED


# --------------------------------------------------------------------------
# WfCommons WfInstances -> eligible real DAG instances
# --------------------------------------------------------------------------
def _kahn_ok(n, edges):
    indeg = [0] * n
    out = [[] for _ in range(n)]
    for i, j in edges:
        out[i].append(j)
        indeg[j] += 1
    q = [k for k in range(n) if indeg[k] == 0]
    seen = 0
    while q:
        t = q.pop()
        seen += 1
        for m in out[t]:
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)
    return seen == n


def _cp_s(cycles, edges, ref_hz):
    """Critical path seconds -- same DP as deadline_from_slack."""
    n = len(cycles)
    parents = [[] for _ in range(n)]
    children = [[] for _ in range(n)]
    for i, j in edges:
        children[i].append(j)
        parents[j].append(i)
    indeg = [len(p) for p in parents]
    q = [k for k in range(n) if indeg[k] == 0]
    cp = [0.0] * n
    for k in q:
        cp[k] = cycles[k] / ref_hz
    order = list(q)
    while q:
        t = q.pop(0)
        for m in children[t]:
            cp[m] = max(cp[m], cp[t] + cycles[m] / ref_hz)
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)
                order.append(m)
    return max(cp) if cp else 0.0


def parse_wfinstances(wf_root):
    """Return eligible real instances with measured runtimes + file sizes."""
    import glob
    files = (glob.glob(os.path.join(wf_root, "pegasus", "*", "*.json"))
             + glob.glob(os.path.join(wf_root, "nextflow", "*.json"))
             + glob.glob(os.path.join(wf_root, "makeflow", "*", "*.json")))
    insts = []
    for f in sorted(files):
        try:
            with open(f) as fh:
                d = json.load(fh)
            w = d["workflow"]
            spec = w.get("specification") or {}
            st = spec.get("tasks") or []
            if not (MIN_TASKS <= len(st) <= MAX_TASKS):
                continue
            ex = {t["id"]: float(t["runtimeInSeconds"])
                  for t in (w.get("execution", {}).get("tasks") or [])}
            if any(t["id"] not in ex for t in st):
                continue
            filesz = {x["id"]: float(x["sizeInBytes"])
                      for x in (spec.get("files") or [])}
            idx = {t["id"]: k for k, t in enumerate(st)}
            n = len(st)
            edges = sorted({(idx[p], idx[t["id"]])
                            for t in st for p in (t.get("parents") or [])})
            if not _kahn_ok(n, edges):
                continue
            cycles = [ex[t["id"]] * REF_CPU_HZ for t in st]
            inb = [sum(filesz.get(x, 0.0) for x in (t.get("inputFiles") or [])) * 8.0
                   for t in st]
            outb = [sum(filesz.get(x, 0.0) for x in (t.get("outputFiles") or [])) * 8.0
                    for t in st]
            if max(inb) + max(outb) <= 0.0:
                continue
            fam = os.path.basename(os.path.dirname(f))
            insts.append({
                "name": os.path.basename(f), "family": fam, "n": n,
                "cycles": cycles, "in_bits": inb, "out_bits": outb,
                "edges": edges,
                "cp_raw_s": _cp_s(cycles, edges, DEFAULT.ref_speed_hz),
            })
        except Exception:
            continue
    return insts


# --------------------------------------------------------------------------
# Porto taxi GPS -> real per-vehicle trajectories
# --------------------------------------------------------------------------
def _haversine_m(lon1, lat1, lon2, lat2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def porto_first_trajectories(train_csv, want=WANT_TAXIS):
    """First qualifying (MISSING_DATA=False, >= MIN_PINGS pings) trajectory
    per taxi id, in file order; stops early once `want` taxis are covered."""
    got = {}
    with open(train_csv, newline="") as f:
        rdr = csv.reader(f)
        header = next(rdr)
        ci = {c: k for k, c in enumerate(header)}
        i_taxi, i_miss, i_poly = (ci["TAXI_ID"], ci["MISSING_DATA"],
                                  ci["POLYLINE"])
        for row in rdr:
            tid = row[i_taxi]
            if tid in got or row[i_miss] == "True":
                continue
            poly = row[i_poly]
            if len(poly) < 6 * MIN_PINGS:
                continue
            try:
                pts = json.loads(poly)
            except Exception:
                continue
            if len(pts) >= MIN_PINGS:
                got[tid] = pts
                if len(got) >= want:
                    break
    return got


def porto_mobility(trajs, cfg):
    """150 real vehicles x 25 mobility slots + empirical speed pool.

    Per vehicle: 15 s pings -> segment speeds (haversine/dt, clipped to
    [0, 40] m/s) -> cumulative arclength; 1 s slot grid via linear
    interpolation.  Returns (mobility_rows, speed_pool).
    """
    order = sorted(trajs.keys())
    rng = np.random.default_rng(SEED + 10**6 + 41)
    rng.shuffle(order)
    rows, speed_pool = [], []
    vid = 0
    for tid in order:
        if vid >= N_VEHICLES:
            break
        pts = trajs[tid]
        lons = np.array([p[0] for p in pts])
        lats = np.array([p[1] for p in pts])
        seg = np.array([_haversine_m(lons[k], lats[k], lons[k + 1], lats[k + 1])
                        for k in range(len(pts) - 1)])
        dt = 15.0
        sp = np.clip(seg / dt, 0.0, 40.0)
        if float(sp.mean()) < 1.0:            # parked taxi: skip, use next
            continue
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        t_ping = np.arange(len(pts)) * dt
        slots = np.arange(MOBILITY_SLOTS) * cfg.slot_s
        if slots[-1] > t_ping[-1]:
            continue
        x = np.interp(slots, t_ping, cum)
        spd = np.interp(slots, (t_ping[:-1] + t_ping[1:]) / 2.0, sp)
        for k in range(MOBILITY_SLOTS):
            rows.append([vid, k, round(float(x[k]), 3), round(float(spd[k]), 3)])
        speed_pool.append(float(sp.mean()))
        vid += 1
    return rows, speed_pool


# --------------------------------------------------------------------------
# composition
# --------------------------------------------------------------------------
def reference_cp_pool(ref_dir, cfg):
    """Empirical critical-path seconds of every reference DAG (sorted)."""
    def load(name):
        with open(os.path.join(ref_dir, name), newline="") as f:
            r = csv.reader(f)
            next(r)
            return [row for row in r]
    tasks, edges = {}, {}
    for dag_id, tid, c, _, _ in load("tasks.csv"):
        tasks.setdefault(int(dag_id), []).append((int(tid), float(c)))
    for dag_id, s, t in load("edges.csv"):
        edges.setdefault(int(dag_id), []).append((int(s), int(t)))
    out = []
    for did in sorted(tasks):
        tasks[did].sort()
        n = len(tasks[did])
        cyc = [0.0] * n
        remap = {}
        for k, (tid, c) in enumerate(tasks[did]):
            remap[tid] = k
            cyc[k] = c
        e = [(remap[s], remap[t]) for s, t in edges.get(did, [])]
        out.append(_cp_s(cyc, e, cfg.ref_speed_hz))
    return np.array(sorted(out))


def build(out_dir, wf_root, train_csv, ref_dir, n_dags, cfg=DEFAULT):
    os.makedirs(out_dir, exist_ok=True)
    insts = parse_wfinstances(wf_root)
    print(f"[1/5] real workload instances eligible: {len(insts)}")
    fams = {}
    for it in insts:
        fams[it["family"]] = fams.get(it["family"], 0) + 1
    print("      families:", fams)
    assert len(insts) >= 6, "too few eligible instances"
    assert all(it["cp_raw_s"] > 0 for it in insts)

    ref_cp = reference_cp_pool(ref_dir, cfg)
    print(f"[2/5] reference cp envelope: n={len(ref_cp)} "
          f"med={np.median(ref_cp):.2f}s p90={np.percentile(ref_cp, 90):.2f}s")

    # arrivals: identical procedure to the synthetic reference generator
    rng_arr = np.random.default_rng(SEED + 13)
    arrivals = []
    for v in range(N_VEHICLES):
        t, budget = 0.0, 0
        while t < POOL_HORIZON_S and budget < 500:
            t += float(rng_arr.exponential(1.0 / cfg.arrival_rate_per_veh))
            budget += 1
            if t < POOL_HORIZON_S:
                arrivals.append((v, t))
    if len(arrivals) < n_dags:
        extra = n_dags - len(arrivals)
        vs = rng_arr.integers(0, N_VEHICLES, size=extra)
        ts = rng_arr.uniform(0, POOL_HORIZON_S, size=extra)
        arrivals.extend(zip(vs.tolist(), ts.tolist()))
    arrivals = sorted(arrivals[:n_dags], key=lambda x: (x[1], x[0]))
    print(f"[3/5] arrivals: {len(arrivals)} dags, "
          f"{sum(1 for _, t in arrivals if t <= cfg.horizon_slots * cfg.slot_s)}"
          f" within the {cfg.horizon_slots * cfg.slot_s:.0f}s episode horizon")

    # instance order: seeded permutation, cycled for coverage; target cp:
    # seeded draw from the reference envelope (quantile-preserving)
    rng_ord = np.random.default_rng(SEED + 29)
    order = rng_ord.permutation(len(insts))
    targets = ref_cp[rng_ord.permutation(len(ref_cp))[:n_dags]]

    dag_rows, task_rows, edge_rows = [], [], []
    gammas = []
    for dag_id, (vid_t, t0) in enumerate(arrivals):
        it = insts[order[dag_id % len(insts)]]
        gamma = float(targets[dag_id] / it["cp_raw_s"])
        gammas.append(gamma)
        cycles = [max(c * gamma, MIN_CYCLES) for c in it["cycles"]]
        inb = [b * gamma for b in it["in_bits"]]
        outb = [b * gamma for b in it["out_bits"]]
        g = np.random.default_rng(SEED + dag_id)
        deadline = deadline_from_slack(cycles, it["edges"], cfg, g, t0)
        dag_rows.append([dag_id, vid_t, round(t0, 6), round(deadline, 6),
                         it["n"]])
        for k in range(it["n"]):
            task_rows.append([dag_id, k, f"{cycles[k]:.1f}",
                              f"{inb[k]:.1f}", f"{outb[k]:.1f}"])
        for (i, j) in it["edges"]:
            edge_rows.append([dag_id, i, j])
    print(f"[4/5] workload composed: gamma med={np.median(gammas):.4f} "
          f"range {min(gammas):.4f}..{max(gammas):.4f}")

    trajs = porto_first_trajectories(train_csv)
    print(f"      porto taxis with qualifying trajectories: {len(trajs)}")
    mob_rows, speed_pool = porto_mobility(trajs, cfg)
    assert len(speed_pool) == N_VEHICLES, f"only {len(speed_pool)} vehicles"
    print(f"[5/5] mobility: {len(mob_rows)} real GPS slots, "
          f"mean speed {np.mean(speed_pool):.2f} m/s "
          f"range {min(speed_pool):.2f}..{max(speed_pool):.2f}")

    _write(os.path.join(out_dir, "dags.csv"), COLUMNS["dags"], dag_rows)
    _write(os.path.join(out_dir, "tasks.csv"), COLUMNS["tasks"], task_rows)
    _write(os.path.join(out_dir, "edges.csv"), COLUMNS["edges"], edge_rows)
    _write(os.path.join(out_dir, "mobility.csv"), COLUMNS["mobility"],
           mob_rows)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "generator_seed": SEED,
        "n_dags": len(dag_rows),
        "n_vehicles": N_VEHICLES,
        "pool_horizon_s": POOL_HORIZON_S,
        "mobility_slots": MOBILITY_SLOTS,
        "arrival_rate_per_vehicle": cfg.arrival_rate_per_veh,
        "ring_len_m": cfg.ring_len_m,
        "speed_pool_mps": [round(s, 4) for s in speed_pool],
        "sources": {
            "workload": "WfCommons WfInstances v1.5 (real execution "
                        "traces), Zenodo DOI 10.5281/zenodo.12510982",
            "mobility": "Porto Taxi Service Trajectory dataset, UCI ML "
                        "Repository id 339 (ECML/PKDD 2015 challenge)",
        },
        "notes": "REAL-dataset build. Workload: DAG topology, measured "
                 "runtimes (C1: cycles = runtime x 2.0e9) and file sizes "
                 "(C2: bits = bytes x 8) are real; C3 time-normalisation "
                 "maps each instance's critical path onto the reference "
                 "envelope with bits scaled by the same gamma (compute:"
                 "communication ratio preserved); C4 arrivals per-vehicle "
                 "Poisson + uniform top-up (reference procedure); C5 "
                 "deadlines via the paper's slack rule on the normalised "
                 "DAG; C6 mobility from real Porto GPS trajectories; C7 "
                 "runtime vehicle speeds drawn from the empirical "
                 "per-vehicle mean speeds (speed_pool_mps).",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def _write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wf-root",
                    default=os.path.join(ROOT, "data", "raw",
                                         "wfcommons-WfInstances-1fd7393"))
    ap.add_argument("--train-csv",
                    default=os.path.join(ROOT, "data", "raw", "train.csv"))
    ap.add_argument("--ref", default=os.path.join(ROOT, "data", "reference"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "real"))
    ap.add_argument("--n-dags", type=int, default=2000)
    args = ap.parse_args()
    t0 = time.perf_counter()
    meta = build(args.out, args.wf_root, args.train_csv, args.ref,
                 args.n_dags)
    ds = validate_dir(args.out, n_vehicles_expected=meta["n_vehicles"])
    print(json.dumps({k: v for k, v in meta.items() if k != "notes"},
                     indent=2))
    for line in ds.report:
        print("  ", line)
    print(f"VALIDATION PASSED: {ds.n_dags} DAG records, "
          f"{len(ds.tasks)} task rows, {len(ds.edges)} edge rows, "
          f"{len(ds.mobility)} mobility rows "
          f"({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
