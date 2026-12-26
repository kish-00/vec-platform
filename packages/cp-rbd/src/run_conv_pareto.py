"""Run convergence trace and Pareto front."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd
from config import SimConfig
from simulation import run_convergence_trace, run_pareto_front

RAW = str(HERE.parent / "results" / "raw")
cfg = SimConfig()

print("=== Convergence trace ===", flush=True)
cfg_conv = SimConfig(**{**cfg.to_dict(), "V": 40, "R": 10, "N_subtasks": 10})
df_conv = run_convergence_trace(cfg_conv, n_runs=3)
df_conv.to_csv(os.path.join(RAW, "convergence.csv"), index=False)
print(f"Convergence: {len(df_conv)} rows", flush=True)

print("\n=== Pareto front ===", flush=True)
df_par = run_pareto_front(cfg_conv, n_runs=3)
df_par.to_csv(os.path.join(RAW, "pareto.csv"), index=False)
print(f"Pareto: {len(df_par)} rows", flush=True)
