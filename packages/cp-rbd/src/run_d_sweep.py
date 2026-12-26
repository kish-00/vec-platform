"""Run D sweep only."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd
from config import SimConfig, ALGORITHMS
from simulation import _sweep_parallel

RAW = str(HERE.parent / "results" / "raw")
cfg = SimConfig()

print("=== D sweep ===", flush=True)
scenario_cfgs = [(f"D{D}", SimConfig(**{**cfg.to_dict(),
                                        "D_max_Mbits": float(D)}))
                 for D in cfg.D_sweep]
df_d = _sweep_parallel(cfg, ALGORITHMS, scenario_cfgs, RAW,
                       cfg.n_runs, cfg.T_slots)
df_d.to_csv(os.path.join(RAW, "all_data_size.csv"), index=False)
print(f"D sweep: {len(df_d)} rows", flush=True)
