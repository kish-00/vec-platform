"""Synthetic reference dataset generator (schema-conformant, fixed seeds).

Purpose: the full experiment suite runs end-to-end NOW against this dataset;
the client's real dataset drops in later with ZERO code changes (same schema,
same loader). Generation is fully reproducible: workflow k uses derived seed
GLOBAL_SEED + k, mobility uses GLOBAL_SEED + 10^6.

Design (documented in the PDFs):
  - 2000 DAG records; per-vehicle Poisson arrivals over a 60 s pool horizon;
  - 6-8 tasks per DAG, layered, adjacent-layer edges;
  - relative deadline D = slack * critical-path estimate (paper §III-A);
  - mobility for 150 vehicles x 25 slots (ring road, random speeds/directions).
"""
import json
import os
import numpy as np

from ..config import DEFAULT, GLOBAL_SEED, SystemConfig
from ..core.dag import random_workflow, deadline_from_slack
from .schema import COLUMNS, SCHEMA_VERSION

N_DAGS = 2000
N_VEHICLES = 150
POOL_HORIZON_S = 60.0
MOBILITY_SLOTS = 25


def generate_reference(out_dir: str, cfg: SystemConfig = DEFAULT,
                       n_dags: int = N_DAGS, seed: int = GLOBAL_SEED) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    # per-vehicle Poisson arrival processes over the pool horizon
    rng_arr = np.random.default_rng(seed + 7)
    arrivals = []                                   # (vehicle, time)
    for v in range(N_VEHICLES):
        t, while_budget = 0.0, 0
        while t < POOL_HORIZON_S and while_budget < 500:
            dt = float(rng_arr.exponential(1.0 / cfg.arrival_rate_per_veh / 1.0))
            t += dt
            while_budget += 1
            if t < POOL_HORIZON_S:
                arrivals.append((v, t))
        # NOTE: rate above yields ~ n_dags records in expectation; if short,
        # top up uniformly below (documented).
    if len(arrivals) < n_dags:
        extra = n_dags - len(arrivals)
        vs = rng_arr.integers(0, N_VEHICLES, size=extra)
        ts = rng_arr.uniform(0, POOL_HORIZON_S, size=extra)
        arrivals.extend(zip(vs.tolist(), ts.tolist()))
    arrivals = sorted(arrivals[:n_dags], key=lambda x: (x[1], x[0]))

    dag_rows, task_rows, edge_rows = [], [], []
    for dag_id, (vid, t0) in enumerate(arrivals):
        g = np.random.default_rng(seed + dag_id)     # reproducible per record
        wf = random_workflow(g, wid=dag_id, vehicle_id=vid, arrival=t0, cfg=cfg)
        dag_rows.append([dag_id, vid, round(t0, 6), round(wf.deadline_rel, 6),
                         wf.n_tasks])
        for tid, task in wf.tasks.items():
            task_rows.append([dag_id, tid, f"{task.cycles:.1f}",
                              f"{task.in_bits:.1f}", f"{task.out_bits:.1f}"])
        for (i, j) in wf.edges:
            edge_rows.append([dag_id, i, j])

    mobility_rows = []
    rng_m = np.random.default_rng(seed + 10**6)
    speeds = rng_m.uniform(*cfg.veh_speed_range, size=N_VEHICLES)
    dirs = rng_m.choice([-1.0, 1.0], size=N_VEHICLES)
    L = cfg.ring_len_m
    for v in range(N_VEHICLES):
        x0 = float(rng_m.uniform(0, L))
        sp = float(speeds[v]) * float(dirs[v])
        for k in range(MOBILITY_SLOTS):
            x = (x0 + sp * k * cfg.slot_s) % L
            mobility_rows.append([v, k, round(x, 3), round(sp, 3)])

    _write(os.path.join(out_dir, "dags.csv"), COLUMNS["dags"], dag_rows)
    _write(os.path.join(out_dir, "tasks.csv"), COLUMNS["tasks"], task_rows)
    _write(os.path.join(out_dir, "edges.csv"), COLUMNS["edges"], edge_rows)
    _write(os.path.join(out_dir, "mobility.csv"), COLUMNS["mobility"],
           mobility_rows)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "generator_seed": seed,
        "n_dags": len(dag_rows),
        "n_vehicles": N_VEHICLES,
        "pool_horizon_s": POOL_HORIZON_S,
        "mobility_slots": MOBILITY_SLOTS,
        "arrival_rate_per_vehicle": cfg.arrival_rate_per_veh,
        "ring_len_m": cfg.ring_len_m,
        "notes": "Synthetic reference dataset (schema-conformant). The "
                 "client's real dataset drops in by replacing these files "
                 "with identical column layout; see sacra/data/schema.py.",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def _write(path, header, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
