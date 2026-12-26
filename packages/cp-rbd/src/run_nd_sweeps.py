"""Run N and D sweeps sequentially."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd
from config import SimConfig, ALGORITHMS
from simulation import _sweep_parallel

RAW = str(HERE.parent / "results" / "raw")
cfg = SimConfig()

# N sweep
print("=== N sweep ===", flush=True)
scenario_cfgs = [(f"N{N}", SimConfig(**{**cfg.to_dict(), "N_subtasks": int(N)}))
                 for N in cfg.N_sweep]
df_n = _sweep_parallel(cfg, ALGORITHMS, scenario_cfgs, RAW,
                       cfg.n_runs, cfg.T_slots)
df_n.to_csv(os.path.join(RAW, "all_dag_size.csv"), index=False)
print(f"N sweep: {len(df_n)} rows", flush=True)

# D sweep
print("\n=== D sweep ===", flush=True)
scenario_cfgs = [(f"D{D}", SimConfig(**{**cfg.to_dict(),
                                        "D_max_Mbits": float(D)}))
                 for D in cfg.D_sweep]
df_d = _sweep_parallel(cfg, ALGORITHMS, scenario_cfgs, RAW,
                       cfg.n_runs, cfg.T_slots, file_prefix="D")
df_d.to_csv(os.path.join(RAW, "all_data_size.csv"), index=False)
print(f"D sweep: {len(df_d)} rows", flush=True)
