"""
run_sweeps.py
=============
Run sweeps independently, saving progress to disk so we can resume if needed.
"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

from config import ALGORITHMS, SimConfig
from simulation import (
    run_convergence_trace,
    run_pareto_front,
    sweep_dag_size,
    sweep_data_size,
    sweep_rsus,
    sweep_vehicles,
)

OUT = str(HERE.parent / "results")
RAW = os.path.join(OUT, "raw")
os.makedirs(RAW, exist_ok=True)

cfg = SimConfig()

def log(msg):
    print(msg, flush=True)

sweep_name = sys.argv[1] if len(sys.argv) > 1 else "all"
t0 = time.time()

if sweep_name in ("all", "vehicles"):
    log("\n=== V sweep ===")
    df = sweep_vehicles(cfg, ALGORITHMS, RAW,
                        n_runs=cfg.n_runs, n_slots=cfg.T_slots)
    df.to_csv(os.path.join(RAW, "all_vehicles.csv"), index=False)
    log(f"V sweep done in {time.time()-t0:.1f}s")

if sweep_name in ("all", "rsus"):
    log("\n=== R sweep ===")
    t1 = time.time()
    df = sweep_rsus(cfg, ALGORITHMS, RAW,
                    n_runs=cfg.n_runs, n_slots=cfg.T_slots)
    df.to_csv(os.path.join(RAW, "all_rsus.csv"), index=False)
    log(f"R sweep done in {time.time()-t1:.1f}s")

if sweep_name in ("all", "dag_size"):
    log("\n=== N sweep ===")
    t1 = time.time()
    df = sweep_dag_size(cfg, ALGORITHMS, RAW,
                        n_runs=cfg.n_runs, n_slots=cfg.T_slots)
    df.to_csv(os.path.join(RAW, "all_dag_size.csv"), index=False)
    log(f"N sweep done in {time.time()-t1:.1f}s")

if sweep_name in ("all", "data_size"):
    log("\n=== D sweep ===")
    t1 = time.time()
    df = sweep_data_size(cfg, ALGORITHMS, RAW,
                         n_runs=cfg.n_runs, n_slots=cfg.T_slots)
    df.to_csv(os.path.join(RAW, "all_data_size.csv"), index=False)
    log(f"D sweep done in {time.time()-t1:.1f}s")

if sweep_name in ("all", "convergence"):
    log("\n=== Convergence trace ===")
    t1 = time.time()
    cfg_conv = SimConfig(**{**cfg.to_dict(), "V": 40, "R": 10, "N_subtasks": 10})
    df = run_convergence_trace(cfg_conv, n_runs=max(cfg.n_runs // 2, 3))
    df.to_csv(os.path.join(RAW, "convergence.csv"), index=False)
    log(f"Convergence done in {time.time()-t1:.1f}s")

if sweep_name in ("all", "pareto"):
    log("\n=== Pareto front ===")
    t1 = time.time()
    cfg_par = SimConfig(**{**cfg.to_dict(), "V": 40, "R": 10, "N_subtasks": 10})
    df = run_pareto_front(cfg_par, n_runs=max(cfg.n_runs // 2, 3))
    df.to_csv(os.path.join(RAW, "pareto.csv"), index=False)
    log(f"Pareto done in {time.time()-t1:.1f}s")

log(f"\nTotal time: {time.time()-t0:.1f}s")
