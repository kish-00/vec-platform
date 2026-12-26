"""Rebuild results/summary.{json,csv} from results/checkpoint.json.

No cell recomputation: per-rep metrics are already stored in the checkpoint;
this script only re-runs aggregate_reps + the summary writers.
"""
import ast
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sacra.experiments.metrics import aggregate_reps
from sacra.experiments.runner import _write_summary_csv

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=RES)
    args = ap.parse_args()
    RES_L = args.res
    ck = json.load(open(os.path.join(RES_L, "checkpoint.json")))
    cells = ck["cells"]
    # group per-rep metrics by (method, density)
    grouped = {}
    for k, v in cells.items():
        m, d, r = ast.literal_eval(k)
        grouped.setdefault((m, d), {})[r] = v["metrics"]
    # ordered method x density list, mirroring run_suite output
    methods, densities = [], []
    for (m, d) in grouped:
        if m not in methods:
            methods.append(m)
    densities = sorted({d for (_, d) in grouped})
    summary_rows = []
    for m in methods:
        for d in densities:
            per = grouped.get((m, d), {})
            per_rep = [per[r] for r in sorted(per)]
            if not per_rep:
                continue
            agg = aggregate_reps(per_rep)
            agg.update({"method": m, "density": d})
            summary_rows.append(agg)
    with open(os.path.join(RES_L, "summary.json"), "w") as f:
        json.dump(summary_rows, f, indent=1, default=float)
    _write_summary_csv(summary_rows, os.path.join(RES_L, "summary.csv"))
    print(f"re-aggregated {len(summary_rows)} rows "
          f"from {len(cells)} stored cells -> {RES_L}/summary.csv")


if __name__ == "__main__":
    main()
