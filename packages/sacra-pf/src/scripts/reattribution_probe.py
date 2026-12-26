"""Re-attribution probe (review P1-3): decompose SACRA-PF real-data
rejections into (a) Eq. 39-40 gate removals, (b) conformal ladder
rejections, (c) infeasible routes -- over paired test streams.

Writes results_real/reattribution.json + prints a per-density table.
"""
import json
import os
import sys

sys.path.insert(0, "/home/z/my-project")
import numpy as np

from sacra.config import DEFAULT as CFG, GLOBAL_SEED
from sacra.core.network import Network
from sacra.data.ingest import EpisodeSampler
from sacra.data.schema import validate_dir
from sacra.experiments.runner import _cell_seeds, _n_episodes
from sacra.select.calibration import run_lifecycle

ROOT = "/home/z/my-project"
DENSITIES = [30, 60, 90, 120, 150]
REPS = (0, 1, 2)                       # 3 reps per density is plenty

ds = validate_dir(os.path.join(ROOT, "data", "real"), n_vehicles_expected=150)
sampler = EpisodeSampler(ds, CFG)
meta = json.load(open(os.path.join(ROOT, "data", "real", "meta.json")))
speed_pool = meta.get("speed_pool_mps")

out = {}
for d in DENSITIES:
    agg = {"arrivals": 0, "admitted": 0, "ladder_rejected": 0,
           "no_feasible": 0, "arr_gate_blocked": 0, "gate_routes_blocked": 0,
           "cand_routes": 0, "q_source": {}, "n_val": [], "n_pilot": []}
    for rep in REPS:
        stream_seed, m_seed = _cell_seeds("SACRA-PF", d, rep)
        rng = np.random.default_rng(stream_seed)
        net = Network(CFG, d, np.random.default_rng(stream_seed + 1),
                      CFG.horizon_slots, speed_pool=speed_pool)
        eps = [sampler.sample_episode(d, rng) for _ in range(_n_episodes(CFG))]
        res = run_lifecycle(CFG, net, eps, d, m_seed, sampler=sampler)
        for dec in res.decisions_test:
            agg["arrivals"] += 1
            agg["cand_routes"] += dec.n_cands
            agg["gate_routes_blocked"] += dec.n_gate_blocked
            if dec.n_gate_blocked:
                agg["arr_gate_blocked"] += 1
            if dec.admitted:
                agg["admitted"] += 1
            elif dec.n_feasible == 0:
                agg["no_feasible"] += 1
            else:
                agg["ladder_rejected"] += 1
        agg["q_source"][res.q_source] = agg["q_source"].get(res.q_source, 0) + 1
        agg["n_val"].append(res.n_val)
        agg["n_pilot"].append(res.n_pilot)
    n = max(agg["arrivals"], 1)
    row = {
        "reps": len(REPS),
        "arrivals": agg["arrivals"],
        "admitted_frac": agg["admitted"] / n,
        "ladder_rejected_frac": agg["ladder_rejected"] / n,
        "no_feasible_frac": agg["no_feasible"] / n,
        "arr_with_gate_block_frac": agg["arr_gate_blocked"] / n,
        "gate_blocked_route_share": agg["gate_routes_blocked"]
                                     / max(agg["cand_routes"], 1),
        "q_source": agg["q_source"],
        "n_val_mean": float(np.mean(agg["n_val"])),
        "n_pilot_mean": float(np.mean(agg["n_pilot"])),
    }
    out[str(d)] = row
    print(f"d={d:3d} adm={row['admitted_frac']:.3f} "
          f"ladder_rej={row['ladder_rejected_frac']:.3f} "
          f"no_feas={row['no_feasible_frac']:.3f} "
          f"arr_gate_blocked={row['arr_with_gate_block_frac']:.3f} "
          f"routes_gate_blocked={row['gate_blocked_route_share']:.3f} "
          f"qsrc={row['q_source']} n_val={row['n_val_mean']:.0f}")

with open(os.path.join(ROOT, "results_real", "reattribution.json"), "w") as f:
    json.dump(out, f, indent=1)
print("wrote results_real/reattribution.json")
