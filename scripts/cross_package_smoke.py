#!/usr/bin/env python3
"""First cross-package comparison smoke: CP-RBD algorithms (+ conformal
deadline-risk policy variants) vs SACRA-PF admission control, through
shared/harness + shared/runner on identical (density, rep) cells.

Writes per-cell checkpoints under results/cross_package_smoke/raw and the
pooled summary CSVs next to them. Run from the repository root:

    python3 scripts/cross_package_smoke.py [--densities 30 50] [--reps 1]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO), str(REPO / "packages" / "cp-rbd" / "src"),
          str(REPO / "packages" / "sacra-pf" / "src"),
          str(REPO / "packages" / "deadline-risk" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from shared.harness import CompareHarness  # noqa: E402

import adapters as cprbd_adapters  # noqa: E402  (packages/cp-rbd/src)
from adapters_sacra import make_sacra_adapter  # noqa: E402  (packages/sacra-pf/src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--densities", type=float, nargs="+", default=[30.0, 50.0])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", default="results/cross_package_smoke")
    args = ap.parse_args()

    harness = CompareHarness(global_seed=42,
                             results_dir=Path(args.out) / "raw")
    cprbd_adapters.register_all(harness)
    harness.register(make_sacra_adapter("SACRA-PF"))
    harness.register(make_sacra_adapter("MORL-TBER"))

    report = harness.run_all(list(args.densities), args.reps,
                             scenario="cross-package-smoke", resume=True)
    harness.to_csv(report, Path(args.out) / "summary.csv")
    harness.to_csv_per_density(report, Path(args.out) / "by_density.csv")
    print("\nmethods:", sorted(report.summary.keys()))
    for method, m in sorted(report.summary.items()):
        print(f"  {method:18s} R_adm={m.get('R_adm', float('nan')):.3f} "
              f"R_svc={m.get('R_service', float('nan')):.3f}")


if __name__ == "__main__":
    main()
