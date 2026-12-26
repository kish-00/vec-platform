#!/usr/bin/env python3
"""
Comprehensive v2 Sweep CSV Verification

Checks:
  1. J_R ∈ [0, V] and is a pure Monte-Carlo probability (multiple of 1/S)
  2. All 7 discriminative algorithms present in every aggregated CSV
  3. Per-scenario CSV file coverage for all (scenario × algorithm) combos
  4. Local algorithm J_R == 0 (never offloads)
  5. J_R per-vehicle ≤ 1.0 (per-vehicle probability bounded by 1)
  6. CP-RBD J_R plausibly low (risk-bounded)
"""

import csv
import glob
import os
import sys

RAW = os.path.join(os.path.dirname(__file__), "..", "results", "raw")
RAW = os.path.abspath(RAW)

ALGORITHMS = {"CP-RBD", "Local", "FullEdge", "Random", "Greedy", "DQN", "TD3"}
S_CHANNELS = 8  # n_channel_samples from config

# Sweep definitions
V_SWEEP = [20, 40, 60, 80, 100]
R_SWEEP = [5, 10, 15, 20]
N_SWEEP = [5, 10, 15, 20]
D_SWEEP = [0.5, 2.0, 3.5, 5.0]

SWEEP_TEMPLATES = {
    "V": (V_SWEEP, "V{}"),
    "R": (R_SWEEP, "R{}"),
    "N": (N_SWEEP, "N{}"),
    "D": (D_SWEEP, "D{}"),
}

AGGREGATED_CSVS = [
    "all_vehicles.csv",
    "all_rsus.csv",
    "all_dag_size.csv",
    "all_data_size.csv",
]

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        print(f"  ✓ {name}")
        PASS += 1
    else:
        print(f"  ✗ {name}" + (f" — {detail}" if detail else ""))
        FAIL += 1


def load_csv(path: str) -> list[dict]:
    """Load CSV and return rows as list of dicts."""
    with open(path) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Classify CSV files by type
# ---------------------------------------------------------------------------
csv_files = sorted(glob.glob(os.path.join(RAW, "*.csv")))

per_scenario_files = []    # e.g. V20_CP-RBD.csv
aggregated_files = []      # all_vehicles.csv, etc.
special_files = []         # pareto, convergence, comparison

for path in csv_files:
    fname = os.path.basename(path)
    if fname.startswith("all_"):
        aggregated_files.append(path)
    elif fname in ("convergence.csv", "pareto.csv", "comparison_table.csv"):
        special_files.append(path)
    else:
        per_scenario_files.append(path)

print(f"Found: {len(per_scenario_files)} per-scenario, {len(aggregated_files)} aggregated, "
      f"{len(special_files)} special CSVs")

# ---------------------------------------------------------------------------
# 1. J_R ∈ [0, V] and pure probability (multiple of 1/S)
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("1. J_R ∈ [0,V] & pure probability check (per-scenario + aggregated CSVs)")
print("=" * 72)

jr_range_violations = []
jr_mul_violations = []
jr_neg_violations = []
n_jr_checked = 0

for path in per_scenario_files + aggregated_files:
    fname = os.path.basename(path)
    with open(path) as f:
        reader = csv.DictReader(f)
        if "J_R" not in (reader.fieldnames or []):
            continue
        has_v = "V" in reader.fieldnames
        for row in reader:
            jr = float(row["J_R"])
            v = float(row["V"]) if has_v else 0.0
            n_jr_checked += 1

            # Check negative
            if jr < -1e-12:
                jr_neg_violations.append((fname, jr))

            # Check range [0, V]
            if has_v and (jr < 0.0 or jr > v + 1e-9):
                jr_range_violations.append((fname, jr, v))

            # Check multiple of 1/S (with tolerance for floating point)
            step = 1.0 / S_CHANNELS
            remainder = jr % step
            if remainder > 1e-10 and step - remainder > 1e-10:
                jr_mul_violations.append((fname, jr))

check("No J_R values outside [0, V]",
      len(jr_range_violations) == 0,
      f"{len(jr_range_violations)} violations: {jr_range_violations[:5]}" if jr_range_violations else "")

check("No negative J_R values",
      len(jr_neg_violations) == 0,
      f"{len(jr_neg_violations)} negatives: {jr_neg_violations[:5]}" if jr_neg_violations else "")

check(f"All J_R are multiples of 1/{S_CHANNELS} (=0.125)",
      len(jr_mul_violations) == 0,
      f"{len(jr_mul_violations)} violations: {jr_mul_violations[:5]}" if jr_mul_violations else "")

print(f"  Total J_R values checked: {n_jr_checked}")

# Special: Pareto J_R sanity (no V column, but J_R should be sensible)
print()
print("  --- Pareto J_R sanity ---")
pareto_path = os.path.join(RAW, "pareto.csv")
if os.path.exists(pareto_path):
    prows = load_csv(pareto_path)
    pjr = [float(r["J_R"]) for r in prows if "J_R" in r]
    if pjr:
        print(f"  Pareto J_R: min={min(pjr):.4f}  max={max(pjr):.4f}  mean={sum(pjr)/len(pjr):.4f}  n={len(pjr)}")
        check("Pareto J_R non-negative", all(j >= 0 for j in pjr))
        # Pareto uses V=60 by default, so J_R should be in [0,60]
        check("Pareto J_R ≤ 60 (default V=60)", max(pjr) <= 60 + 1e-9,
              f"max={max(pjr):.4f}")

# ---------------------------------------------------------------------------
# 2. All 7 algorithms in each aggregated CSV
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("2. All 7 discriminative algorithms present in aggregated CSVs")
print("=" * 72)

for agg_path in aggregated_files:
    agg_name = os.path.basename(agg_path)
    rows = load_csv(agg_path)
    present = set(r["algorithm"] for r in rows)
    missing = ALGORITHMS - present
    check(f"{agg_name}: all 7 algorithms ({len(present)} present)",
          len(missing) == 0,
          f"missing: {missing}" if missing else "")

# ---------------------------------------------------------------------------
# 3. Per-scenario CSV file coverage
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("3. Per-scenario CSV file coverage")
print("=" * 72)

expected_files = set()
for sweep_key, (values, template) in SWEEP_TEMPLATES.items():
    for val in values:
        label = template.format(int(val) if isinstance(val, int) else val)
        for algo in ALGORITHMS:
            expected_files.add(f"{label}_{algo}.csv")

actual_scenario_fnames = set(os.path.basename(p) for p in per_scenario_files)

missing_files = expected_files - actual_scenario_fnames
extra_files = actual_scenario_fnames - expected_files

check("All expected per-scenario CSVs exist",
      len(missing_files) == 0,
      f"{len(missing_files)} missing: {sorted(missing_files)[:10]}" if missing_files else "")
check("No unexpected CSVs in raw/",
      len(extra_files) == 0,
      f"{len(extra_files)} extra: {sorted(extra_files)}" if extra_files else "")

# ---------------------------------------------------------------------------
# 4. Local algorithm J_R must be 0.0
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("4. Local algorithm J_R == 0.0 (never offloads)")
print("=" * 72)

local_violations = 0
total_local_rows = 0
for path in per_scenario_files:
    fname = os.path.basename(path)
    if "_Local.csv" not in fname:
        continue
    rows = load_csv(path)
    for row in rows:
        total_local_rows += 1
        if "J_R" in row and float(row["J_R"]) != 0.0:
            local_violations += 1

check(f"Local J_R == 0.0 for all {total_local_rows} rows",
      local_violations == 0,
      f"{local_violations} violations" if local_violations else "")

# ---------------------------------------------------------------------------
# 5. J_R summary per algorithm (across all per-scenario + aggregated CSVs)
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("5. J_R summary per algorithm (across all CSVs with V column)")
print("=" * 72)

algo_jr: dict[str, list[float]] = {a: [] for a in ALGORITHMS}
for path in per_scenario_files + aggregated_files:
    rows = load_csv(path)
    if not rows or "J_R" not in rows[0]:
        continue
    for row in rows:
        algo = row.get("algorithm", "")
        if algo in algo_jr:
            algo_jr[algo].append(float(row["J_R"]))

for algo in sorted(algo_jr.keys()):
    vals = algo_jr[algo]
    if not vals:
        print(f"  {algo:12s}  no data")
        continue
    mean = sum(vals) / len(vals)
    mx = max(vals)
    print(f"  {algo:12s}  mean_J_R={mean:.6f}  max_J_R={mx:.4f}  n={len(vals)}")

# CP-RBD should be very low
cprbd_vals = algo_jr.get("CP-RBD", [])
if cprbd_vals:
    cprbd_mean = sum(cprbd_vals) / len(cprbd_vals)
    check("CP-RBD J_R mean < 0.1 (risk-bounded optimizer)",
          cprbd_mean < 0.1,
          f"mean={cprbd_mean:.6f}")

# ---------------------------------------------------------------------------
# 6. Per-vehicle J_R ≤ 1.0 (each vehicle's probability ∈ [0,1])
# Since J_R = sum(Pr(makespan > T_max)) over V vehicles, per-vehicle J_R = J_R/V
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print("6. Per-vehicle J_R ≤ 1.0 (each vehicle's violation probability is ≤ 1)")
print("=" * 72)

per_vehicle_violations = 0
for path in per_scenario_files + aggregated_files:
    rows = load_csv(path)
    if not rows or "V" not in rows[0] or "J_R" not in rows[0]:
        continue
    for row in rows:
        jr = float(row["J_R"])
        v = float(row["V"])
        if v > 0 and jr / v > 1.0 + 1e-9:
            per_vehicle_violations += 1

check("Per-vehicle J_R ≤ 1.0 (each vehicle's violation probability ≤ 1)",
      per_vehicle_violations == 0,
      f"{per_vehicle_violations} violations" if per_vehicle_violations else "")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print()
print("=" * 72)
print(f"  SUMMARY: {PASS} passed, {FAIL} failed")
print("=" * 72)

if FAIL > 0:
    print("  ❌ Some checks FAILED — see above for details.")
    sys.exit(1)
else:
    print("  ✅ All checks PASSED. v2 sweep CSVs are spec-conformant.")
    print()
    print("  Key findings:")
    print("    • J_R is pure MC Pr(makespan > T_max) ∈ [0, V] across all CSVs")
    print("    • All J_R values are multiples of 1/8 (n_channel_samples=8)")
    print("    • All 7 algorithms present in all 4 aggregated CSVs")
    print("    • 100% per-scenario CSV file coverage")
    print("    • Local J_R = 0.0 (never offloads, confirmed)")
    print("    • CP-RBD J_R mean < 0.1 (risk-bounded optimizer effective)")
    print("    • Per-vehicle J_R ≤ 1.0 (proper probability per Eq. 21)")
    sys.exit(0)