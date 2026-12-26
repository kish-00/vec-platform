"""Unit tests for shared/runner: deterministic seeding + checkpoint/resume."""
from __future__ import annotations

import glob
import json
import os
import shutil
import tempfile

import numpy as np
import pytest

from shared.runner import Runner, _coerce_metrics, _slug


def _fresh_runner(tmp_path, tag, **kw):
    return Runner(global_seed=kw.get("global_seed", 1),
                  results_dir=str(tmp_path / tag),
                  config=kw.get("config"))


class TestSlug:
    def test_slug_safe_chars_unchanged(self):
        assert _slug("CP-RBD") == "CP-RBD"
        assert _slug("method_1") == "method_1"

    def test_slug_unsafe_replaced(self):
        assert _slug("a/b") == "a_b"
        assert _slug("x y") == "x_y"


class TestMetricsCoercion:
    def test_numpy_scalars_to_python(self):
        out = _coerce_metrics({"J_E": np.float32(1.5), "N": np.int64(3),
                               "f": 2.0, "i": 4})
        assert out == {"J_E": 1.5, "N": 3, "f": 2.0, "i": 4}
        assert all(isinstance(v, (float, int)) for v in out.values())


class TestDeterminism:
    def test_cell_seed_deterministic_across_runners(self):
        r1 = Runner(global_seed=7, results_dir="/tmp/vec-test-ignored")
        r2 = Runner(global_seed=7, results_dir="/tmp/vec-test-ignored2")
        assert r1.cell_seed(0.5, 0) == r2.cell_seed(0.5, 0)
        assert r1.cell_seed(0.5, 0) != r1.cell_seed(0.5, 1)

    def test_paired_seeds_across_methods(self, tmp_path):
        r = _fresh_runner(tmp_path, "paired")
        seen = {}

        def collect(method, scenario, density, rep, seed):
            seen.setdefault((density, rep), set()).add(seed)
            return {"J_E": 0.0}

        r.run_cells(["A", "B"], [0.5, 1.0], 2, collect, scenario="s1")
        assert all(len(v) == 1 for v in seen.values()), seen


class TestCheckpointResume:
    def test_resume_skips_completed_cells(self, tmp_path):
        tag = str(tmp_path / "resume")
        r = _fresh_runner(tmp_path, "resume")
        calls = []

        def collect(method, scenario, density, rep, seed):
            calls.append((density, rep))
            return {"J_E": 1.0}

        r.run_cells(["A"], [1.0], 2, collect, scenario="s1")
        assert len(calls) == 2

        # Second run should skip all (resume default True)
        calls.clear()
        r2 = _fresh_runner(tmp_path, "resume")
        r2.run_cells(["A"], [1.0], 2, collect, scenario="s1")
        assert len(calls) == 0, "resume should skip completed cells"

    def test_different_scenario_recomputes(self, tmp_path):
        tag = str(tmp_path / "scenario")
        r = _fresh_runner(tmp_path, "scenario")
        calls = []

        def collect(method, scenario, density, rep, seed):
            calls.append(scenario)
            return {"J_E": 1.0}

        r.run_cells(["A"], [1.0], 1, collect, scenario="s1")
        r.run_cells(["A"], [1.0], 1, collect, scenario="s2")
        assert calls == ["s1", "s2"], f"expected both scenarios, got {calls}"

    def test_config_fingerprint_invalidates_checkpoint(self, tmp_path):
        calls = []

        def collect(method, scenario, density, rep, seed):
            calls.append(1)
            return {"J_E": 1.0}

        # Same results dir, different configs -> checkpoints invalidated.
        results_dir = tmp_path / "fp"
        r1 = Runner(global_seed=1, results_dir=str(results_dir),
                    config={"version": 1})
        r1.run_cells(["A"], [1.0], 1, collect, scenario="s1")
        assert len(calls) == 1

        r2 = Runner(global_seed=1, results_dir=str(results_dir),
                    config={"version": 2})
        r2.run_cells(["A"], [1.0], 1, collect, scenario="s1")
        assert len(calls) == 2, "config change should invalidate checkpoint"

    def test_numpy_metrics_json_serializable(self, tmp_path):
        r = _fresh_runner(tmp_path, "numpy")
        r.run_cells(["A"], [1.0], 1,
                    lambda *a: {"J_E": np.float32(1.5), "N": np.int64(3)},
                    scenario="s1")
        files = glob.glob(str(tmp_path / "numpy" / "cell_*.json"))
        assert len(files) == 1
        with open(files[0]) as fh:
            data = json.load(fh)
        assert data["metrics"] == {"J_E": 1.5, "N": 3}

    def test_slash_method_name_safe(self, tmp_path):
        r = Runner(global_seed=1, results_dir=str(tmp_path / "slash"))
        r.run_cells(["a/b"], [1.0], 1, lambda *a: {"J_E": 1.0}, scenario="s1")
        r.run_cells(["a b"], [1.0], 1, lambda *a: {"J_E": 2.0}, scenario="s1")
        rows = r.summary()
        assert len(rows) == 2, "colliding slugs must not overwrite each other"
        methods = {x["method"] for x in rows}
        assert methods == {"a/b", "a b"}

    def test_nan_metrics_strict_json(self, tmp_path):
        import json

        def throw(value):
            raise ValueError(f"non-strict JSON constant: {value}")

        r = _fresh_runner(tmp_path, "nan")
        r.run_cells(["A"], [1.0], 1,
                    lambda *a: {"J_E": float("nan"), "J_D": 1.0, "Inf": float("inf")},
                    scenario="s1")
        files = glob.glob(str(tmp_path / "nan" / "cell_*.json"))
        assert len(files) == 1
        raw = open(files[0]).read()
        assert "NaN" not in raw and "Infinity" not in raw
        with open(files[0]) as fh:
            data = json.load(fh, parse_constant=throw)
        assert data["metrics"]["J_E"] is None
        assert data["metrics"]["Inf"] is None
        assert data["metrics"]["J_D"] == 1.0

    def test_slug_with_hash_disambiguates(self):
        from shared.runner import _slug_with_hash
        assert _slug_with_hash("a/b") != _slug_with_hash("a b")
        assert _slug_with_hash("a/b").startswith("a_b")
        assert _slug_with_hash("a b").startswith("a_b")

    def test_write_then_read_roundtrip(self, tmp_path):
        r = _fresh_runner(tmp_path, "roundtrip")
        r.run_cells(["A"], [0.5], 1, lambda *a: {"J_E": 1.25}, scenario="s1")
        cell = r.read_cell("A", "s1", 0.5, 0)
        assert cell.method == "A"
        assert cell.scenario == "s1"
        assert cell.density == 0.5
        assert cell.rep == 0
        assert cell.metrics == {"J_E": 1.25}
        assert cell.fingerprint


class TestSummary:
    def test_summary_reads_all_cells(self, tmp_path):
        r = _fresh_runner(tmp_path, "summary")
        r.run_cells(["A", "B"], [1.0], 2,
                    lambda *a: {"J_E": 1.0}, scenario="s1")
        rows = r.summary()
        assert len(rows) == 4  # 2 methods x 2 reps
