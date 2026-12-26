"""Complete missing R sweep CP-RBD runs and write combined CSV."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd
from config import SimConfig, ALGORITHMS
from simulation import _run_algo_scenario_worker

RAW = str(HERE.parent / "results" / "raw")
cfg = SimConfig()

# Missing: R15_CP-RBD, R20_CP-RBD
missing = [
    (SimConfig(**{**cfg.to_dict(), "R": 15}), "R15", "CP-RBD"),
    (SimConfig(**{**cfg.to_dict(), "R": 20}), "R20", "CP-RBD"),
]

for c, name, algo in missing:
    print(f"Running {name}/{algo}...", flush=True)
    df = _run_algo_scenario_worker((c.to_dict(), algo, name, cfg.n_runs, cfg.T_slots))
    df.to_csv(os.path.join(RAW, f"{name}_{algo}.csv"), index=False)
    print(f"  Done: {len(df)} rows", flush=True)

# Combine all R* CSVs
import glob
r_files = sorted(glob.glob(os.path.join(RAW, "R*_*.csv")))
dfs = [pd.read_csv(f) for f in r_files]
combined = pd.concat(dfs, ignore_index=True)
combined.to_csv(os.path.join(RAW, "all_rsus.csv"), index=False)
print(f"\nCombined R sweep: {len(combined)} rows -> all_rsus.csv")
