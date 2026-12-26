"""End-to-end smoke test for the CP-RBD real-data driver.

Runs ``run_with_real_data.py --smoke`` in a subprocess (exactly as CI does) and
asserts the artefact contract: the smoke CSV exists, carries the expected
columns, covers all seven algorithms, and contains only finite numeric values.
This is the credibility check that the whole CP-RBD pipeline finishes and emits
sane results on the real AVN/EV datasets.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CP_RBD = Path(__file__).resolve().parents[1]        # .../packages/cp-rbd
SRC = CP_RBD / "src"
SMOKE_CSV = (CP_RBD / "results" / "raw" / "smoke_V50_all.csv")

# Per-slot record schema written by run_real_scenario().
SMOKE_COLS = [
    "scenario", "algorithm", "V", "R", "N", "D_max",
    "run_id", "slot", "J_E", "J_D", "J_B", "J_R",
]
METRIC_COLS = ["J_E", "J_D", "J_B", "J_R"]

# Canonical algorithm set the smoke run must produce (see config.ALGORITHMS).
EXPECTED_ALGOS = {
    "Local", "FullEdge", "Random", "Greedy", "DQN", "TD3", "CP-RBD",
}


@pytest.fixture(scope="module")
def smoke_df() -> pd.DataFrame:
    """Execute the smoke driver once for the whole module, then load its CSV."""
    proc = subprocess.run(
        [sys.executable, str(SRC / "run_with_real_data.py"), "--smoke"],
        cwd=str(SRC),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        pytest.fail(
            "CP-RBD smoke run failed:\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    assert SMOKE_CSV.is_file(), f"expected smoke CSV at {SMOKE_CSV}"
    return pd.read_csv(SMOKE_CSV)


def test_smoke_csv_has_expected_columns(smoke_df: pd.DataFrame):
    assert list(smoke_df.columns) == SMOKE_COLS
    assert not smoke_df.empty


def test_smoke_covers_all_algorithms(smoke_df: pd.DataFrame):
    assert set(smoke_df["algorithm"]) == EXPECTED_ALGOS


def test_smoke_scenario_is_v50(smoke_df: pd.DataFrame):
    assert set(smoke_df["scenario"]) == {"smoke_V50"}
    assert (smoke_df["V"] == 50).all()
    assert (smoke_df["R"] == 10).all()


def test_smoke_metrics_are_finite(smoke_df: pd.DataFrame):
    for col in METRIC_COLS:
        values = smoke_df[col].to_numpy(dtype=float)
        assert np.isfinite(values).all(), f"non-finite values in {col}"


def test_smoke_energy_and_delay_are_positive(smoke_df: pd.DataFrame):
    means = smoke_df.groupby("algorithm")[["J_E", "J_D"]].mean()
    assert (means["J_E"] > 0).all()
    assert (means["J_D"] > 0).all()
