#!/usr/bin/env python3
"""Deadline-risk policy smoke: one CSV row per (algo, policy, density, rep)."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridge  # noqa: E402
import sacra_bridge  # noqa: E402

ALGOS = ["Local", "FullEdge", "Random", "Greedy", "DQN", "TD3", "CP-RBD"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", nargs="+", default=ALGOS)
    ap.add_argument("--densities", type=int, nargs="+", default=[50])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--out", default="results/deadline_risk_smoke.csv")
    args = ap.parse_args()

    rows = []
    for algo in args.algos:
        for V in args.densities:
            for rep in range(args.reps):
                cell = bridge.run_cprbd_cell(algo, V, rep, seed=42 + rep,
                                             n_slots=args.slots)
                pols = bridge.evaluate_policies(cell)
                for pol, m in pols.items():
                    row = {"algo": algo, "V": V, "rep": rep, "policy": pol}
                    row.update({k: v for k, v in m.items()})
                    rows.append(row)
                sp = sacra_bridge.evaluate_sacra_policy(cell)
                row = {"algo": algo, "V": V, "rep": rep, "policy": "sacraConf"}
                row.update({k: v for k, v in sp.items()})
                rows.append(row)
                print(f"{algo} V={V} rep={rep} done", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fields: list = []
        for row in rows:
            for k in row:
                if k not in fields:
                    fields.append(k)
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
