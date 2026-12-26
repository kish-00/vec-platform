"""Regression tests for packages/deadline-risk/src/bridge.py: paired-cell
positioning.

``run_cprbd_cell`` must not mutate the scenario cache's shared Vehicle
objects, otherwise later algorithm cells at the same (V, seed) start from
drifted positions and the paired-cell assumption (identical arrival streams
/ contact geometry per cell) is broken. See issue #15.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
for _p in (str(_REPO), str(_REPO / "packages" / "cp-rbd" / "src"),
           str(_REPO / "packages" / "deadline-risk" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bridge  # noqa: E402


def _initial_positions(V: int, seed: int):
    _, vehicles, _, _ = bridge._scenario(V, seed)
    return [v.pos.copy() for v in vehicles]


def test_cache_vehicle_positions_unchanged_after_cell():
    V, seed = 30, 42
    initial = _initial_positions(V, seed)
    bridge.run_cprbd_cell("Local", V, 0, seed=seed, n_slots=4)
    bridge.run_cprbd_cell("CP-RBD", V, 0, seed=seed, n_slots=4)
    _, vehicles_after, _, _ = bridge._scenario(V, seed)
    assert len(vehicles_after) == len(initial)
    for v0, v1 in zip(initial, vehicles_after):
        assert np.allclose(v0, v1.pos), "cached vehicle positions drifted across cells"


def test_record_count_matches_fleet_slots_same_for_all_algos():
    V, seed = 30, 42
    n_slots = 4
    counts = []
    for algo in ("Local", "FullEdge", "CP-RBD"):
        cell = bridge.run_cprbd_cell(algo, V, 0, seed=seed, n_slots=n_slots)
        counts.append(len(cell["records"]))
    # Same V and seed -> identical fleet size -> identical record count for
    # every algorithm at the cell (paired geometry assumption).
    assert counts == [V * n_slots] * 3
