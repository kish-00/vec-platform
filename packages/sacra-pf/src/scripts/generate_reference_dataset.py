"""Generate the synthetic reference dataset (2000 records, fixed seeds)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sacra.config import DEFAULT, GLOBAL_SEED
from sacra.data.synthetic import generate_reference
from sacra.data.schema import validate_dir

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
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "reference"))
    ap.add_argument("--n-dags", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=GLOBAL_SEED)
    args = ap.parse_args()

    meta = generate_reference(args.out, DEFAULT, n_dags=args.n_dags, seed=args.seed)
    ds = validate_dir(args.out, n_vehicles_expected=meta["n_vehicles"])
    print(f"dataset written to {args.out}")
    print(json.dumps(meta, indent=2))
    for line in ds.report:
        print("  ", line)
    print(f"VALIDATION PASSED: {ds.n_dags} DAG records,"
          f" {len(ds.tasks)} task rows, {len(ds.edges)} edge rows,"
          f" {len(ds.mobility)} mobility rows")


if __name__ == "__main__":
    main()
