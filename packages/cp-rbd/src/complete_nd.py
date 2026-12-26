"""Complete missing N sweep CP-RBD runs and run D sweep."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd
from config import SimConfig, ALGORITHMS
from simulation import _run_algo_scenario_worker, _sweep_parallel

RAW = str(HERE.parent / "results" / "raw")
cfg = SimConfig()

# 1) Complete missing N sweep CP-RBD runs
missing_n = [
    (SimConfig(**{**cfg.to_dict(), "N_subtasks": 15}), "N15", "CP-RBD"),
    (SimConfig(**{**cfg.to_dict(), "N_subtasks": 20}), "N20", "CP-RBD"),
]
for c, name, algo in missing_n:
    fpath = os.path.join(RAW, f"{name}_{algo}.csv")
    if os.path.exists(fpath):
        print(f"  Skip {name}/{algo} (already exists)", flush=True)
        continue
    print(f"Running {name}/{algo}...", flush=True)
    df = _run_algo_scenario_worker((c.to_dict(), algo, name, cfg.n_runs, cfg.T_slots))
    df.to_csv(fpath, index=False)
    print(f"  Done: {len(df)} rows", flush=True)

# Combine all N* CSVs
import glob
n_files = sorted(glob.glob(os.path.join(RAW, "N*_*.csv")))
dfs = [pd.read_csv(f) for f in n_files]
combined = pd.concat(dfs, ignore_index=True)
combined.to_csv(os.path.join(RAW, "all_dag_size.csv"), index=False)
print(f"\nCombined N sweep: {len(combined)} rows -> all_dag_size.csv", flush=True)

# 2) D sweep
print("\n=== D sweep ===", flush=True)
scenario_cfgs = [(f"D{D}", SimConfig(**{**cfg.to_dict(),
                                        "D_max_Mbits": float(D)}))
                 for D in cfg.D_sweep]
df_d = _sweep_parallel(cfg, ALGORITHMS, scenario_cfgs, RAW,
                       cfg.n_runs, cfg.T_slots, file_prefix="D")
df_d.to_csv(os.path.join(RAW, "all_data_size.csv"), index=False)
print(f"D sweep: {len(df_d)} rows", flush=True)
