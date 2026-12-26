#!/usr/bin/env bash
# Smoke test for the full VEC research platform.
# Runs each package's smoke test in sequence. Exit non-zero on failure.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FAIL=0

echo "============================================================"
echo "VEC Research Platform — smoke test"
echo "ROOT: $ROOT"
echo "============================================================"

# --- CP-RBD ---
echo ""
echo "--- [1/3] CP-RBD smoke test ---"
cd "$ROOT/packages/cp-rbd/src"
if python3 run_with_real_data.py --smoke > /tmp/vec-smoke-cp-rbd.log 2>&1; then
  echo "CP-RBD: PASS"
else
  echo "CP-RBD: FAIL (see /tmp/vec-smoke-cp-rbd.log)"
  FAIL=1
fi

# --- SACRA-PF ---
echo ""
echo "--- [2/3] SACRA-PF smoke test (pytest) ---"
cd "$ROOT/packages/sacra-pf/src"
if python3 -m pytest tests/ -q > /tmp/vec-smoke-sacra-pf.log 2>&1; then
  echo "SACRA-PF: PASS"
else
  echo "SACRA-PF: FAIL (see /tmp/vec-smoke-sacra-pf.log)"
  FAIL=1
fi

# --- VFC-Offloading-RL ---
echo ""
echo "--- [3/3] VFC-Offloading-RL import test ---"
cd "$ROOT/packages/vfc-offloading-rl/src"
if python3 -c "import vfcenv; print('VFC env imports OK')" > /tmp/vec-smoke-vfc.log 2>&1; then
  echo "VFC-Offloading-RL: PASS"
else
  echo "VFC-Offloading-RL: FAIL (see /tmp/vec-smoke-vfc.log)"
  FAIL=1
fi

echo ""
echo "============================================================"
if [ "$FAIL" -eq 0 ]; then
  echo "All smoke tests PASSED"
else
  echo "One or more smoke tests FAILED"
fi
echo "============================================================"
exit "$FAIL"
