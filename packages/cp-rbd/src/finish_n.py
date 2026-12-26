"""Combine existing N sweep data and run D sweep separately."""
import os, sys, glob
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd
from config import SimConfig, ALGORITHMS
from simulation import _run_algo_scenario_worker, _sweep_parallel

RAW = str(HERE.parent / "results" / "raw")
cfg = SimConfig()

# 1) Run N20_CP-RBD if missing
fpath = os.path.join(RAW, "N20_CP-RBD.csv")
if not os.path.exists(fpath):
    print("Running N20/CP-RBD...", flush=True)
    c = SimConfig(**{**cfg.to_dict(), "N_subtasks": 20})
    df = _run_algo_scenario_worker((c.to_dict(), "CP-RBD", "N20", cfg.n_runs, cfg.T_slots))
    df.to_csv(fpath, index=False)
    print(f"  Done: {len(df)} rows", flush=True)
else:
    print("N20/CP-RBD already exists", flush=True)

# 2) Combine all N* CSVs
n_files = sorted(glob.glob(os.path.join(RAW, "N*_*.csv")))
dfs = [pd.read_csv(f) for f in n_files]
combined = pd.concat(dfs, ignore_index=True)
combined.to_csv(os.path.join(RAW, "all_dag_size.csv"), index=False)
print(f"Combined N sweep: {len(combined)} rows -> all_dag_size.csv", flush=True)
