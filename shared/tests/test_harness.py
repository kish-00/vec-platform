"""Unit tests for shared/harness: cross-package comparison harness."""
from __future__ import annotations

import os
import shutil
import tempfile

import pytest

from shared.harness import CompareHarness, MethodAdapter


def _fresh_harness(tmp_path, tag):
    return CompareHarness(global_seed=1,
                          results_dir=str(tmp_path / tag))


class TestRegistration:
    def test_register_and_run(self, tmp_path):
        h = _fresh_harness(tmp_path, "reg")
        h.register(MethodAdapter("A", "pkg",
                                 lambda s, d, r, seed: {"J_E": 1.0}))
        rep = h.run_all([0.5], 1)
        assert "A" in rep.summary
        assert rep.summary["A"]["J_E"] == 1.0

    def test_empty_registry_returns_empty_report(self, tmp_path):
        h = _fresh_harness(tmp_path, "empty")
        rep = h.run_all([1.0], 1)
        assert rep.cells == []
        assert rep.summary == {}


class TestCsvExport:
    def test_heterogeneous_keys_union_fields(self, tmp_path):
        h = _fresh_harness(tmp_path, "csv")
        h.register(MethodAdapter("A", "pkg",
                                 lambda s, d, r, seed: {"J_E": 1.0}))
        h.register(MethodAdapter("B", "pkg",
                                 lambda s, d, r, seed: {"J_E": 1.0,
                                                        "J_D": 2.0}))
        rep = h.run_all([0.5], 1)
        path = os.path.join(str(tmp_path), "csv", "out.csv")
        h.to_csv(rep, path)
        with open(path) as f:
            header = f.readline().strip()
        assert "method" in header
        assert "J_E" in header
        assert "J_D" in header  # union of keys

    def test_empty_report_writes_header_only(self, tmp_path):
        h = _fresh_harness(tmp_path, "csv_empty")
        rep = h.run_all([1.0], 1)
        path = os.path.join(str(tmp_path), "csv_empty", "out.csv")
        h.to_csv(rep, path)
        with open(path) as f:
            assert f.readline().strip() == "method"

    def test_summary_includes_std(self, tmp_path):
        h = _fresh_harness(tmp_path, "std")
        h.register(MethodAdapter("A", "pkg",
                                 lambda s, d, r, seed: {"J_E": float(seed % 2)}))
        rep = h.run_all([0.5], 2)
        assert "J_E_std" in rep.summary["A"]

    def test_to_csv_per_density(self, tmp_path):
        h = _fresh_harness(tmp_path, "pd")
        h.register(MethodAdapter("A", "pkg",
                                 lambda s, d, r, seed: {"J_E": d}))
        rep = h.run_all([0.5, 1.0], 1, scenario="s1")
        path = os.path.join(str(tmp_path), "pd", "per_density.csv")
        h.to_csv_per_density(rep, path)
        with open(path) as f:
            lines = [line.strip() for line in f if line.strip()]
        assert lines[0] == "method,density,J_E,J_E_std"
        assert sorted(lines[1:]) == [
            "A,0.5,0.5,0.0",
            "A,1.0,1.0,0.0",
        ]

    def test_to_csv_per_density_empty_report(self, tmp_path):
        h = _fresh_harness(tmp_path, "pd_empty")
        rep = h.run_all([1.0], 1)
        path = os.path.join(str(tmp_path), "pd_empty", "out.csv")
        h.to_csv_per_density(rep, path)
        with open(path) as f:
            assert f.readline().strip() == "method,density"


class TestPairedSeeds:
    def test_all_methods_share_seed_per_cell(self, tmp_path):
        h = _fresh_harness(tmp_path, "paired")
        seeds_seen = {}

        def adapter_run(s, d, r, seed):
            seeds_seen.setdefault((d, r), set()).add(seed)
            return {"J_E": 0.0}

        h.register(MethodAdapter("A", "pkg", adapter_run))
        h.register(MethodAdapter("B", "pkg", adapter_run))
        h.run_all([0.5, 1.0], 2, scenario="s1")
        assert all(len(v) == 1 for v in seeds_seen.values()), seeds_seen
