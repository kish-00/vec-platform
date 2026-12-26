"""Run the SACRA-PF experiment suite.

Usage:
  python scripts/run_experiments.py --quick          # smoke (1 density, 2 reps, 4 methods)
  python scripts/run_experiments.py                  # full protocol (13 methods x 5 densities x 30 reps)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sacra.config import DEFAULT
from sacra.baselines.registry import ALL_METHODS
from sacra.experiments.runner import run_suite

def _find_root():
    """Walk up to the directory holding data/reference (works for the repo
    layout scripts/ at root AND the packaged layout src/scripts/)."""
    p = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        p = os.path.dirname(p)
        if os.path.exists(os.path.join(p, "data", "reference", "dags.csv")):
            return p
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


ROOT = _find_root()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--densities", default="30,60,90,120,150")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "reference"),
                    help="dataset root (data/reference or data/real)")
    ap.add_argument("--out-tag", default=None,
                    help="suffix for the default --out dir when --data is given")
    args = ap.parse_args()

    densities = [int(d) for d in args.densities.split(",")]
    reps = args.reps
    if args.quick:
        methods = ["SACRA-PF", "EMOTO", "ABL-no-conformal", "Dist-TD3"]
        densities = [90]
        reps = 2
    else:
        methods = ALL_METHODS

    if args.out_tag and args.out == os.path.join(ROOT, "results"):
        args.out = os.path.join(ROOT, "results_" + args.out_tag)

    t0 = time.perf_counter()
    rows = run_suite(methods, densities, reps, DEFAULT, args.data, args.out,
                     workers=args.workers, resume=args.resume)
    dt = time.perf_counter() - t0
    print(f"\nsuite complete: {len(rows)} cells in {dt/60:.1f} min "
          f"-> {args.out}/summary.csv")


if __name__ == "__main__":
    main()
