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


class TestPairedDifferences:
    def test_mean_diff_and_pvalues(self, tmp_path):
        h = _fresh_harness(tmp_path, "pdiff")
        values_a = {(0.5, 0): 1.0, (0.5, 1): 2.0, (1.0, 0): 3.0, (1.0, 1): 4.0}
        values_b = {(0.5, 0): 0.5, (0.5, 1): 1.5, (1.0, 0): 2.5, (1.0, 1): 3.5}

        def make(values):
            def run(s, d, r, seed):
                return {"J_E": values[(d, r)]}
            return run

        h.register(MethodAdapter("A", "pkg", make(values_a)))
        h.register(MethodAdapter("B", "pkg", make(values_b)))
        rep = h.run_all([0.5, 1.0], 2)
        pd = h.paired_differences(rep, "A", "B", "J_E")
        assert pd["n_pairs"] == 4
        assert abs(pd["mean_diff"] - 0.5) < 1e-9
        assert abs(pd["std_diff"]) < 1e-9
        assert pd["ci_lo"] <= pd["mean_diff"] <= pd["ci_hi"]
        assert pd["p_ttest"] is None  # zero variance -> no test
        assert 0.0 <= pd["p_wilcoxon"] <= 1.0
        assert 0.0 <= pd["p_wilcoxon"] <= 1.0
        assert len(pd["pairs"]) == 4

    def test_missing_metric_excludes_pairs(self, tmp_path):
        h = _fresh_harness(tmp_path, "pdiffmiss")

        def run_a(s, d, r, seed):
            return {"J_E": 1.0}

        def run_b(s, d, r, seed):
            return {}

        h.register(MethodAdapter("A", "pkg", run_a))
        h.register(MethodAdapter("B", "pkg", run_b))
        rep = h.run_all([0.5], 2)
        pd = h.paired_differences(rep, "A", "B", "J_E")
        assert pd["n_pairs"] == 0
        assert pd["mean_diff"] is None
        assert pd["p_ttest"] is None

    def test_unknown_methods(self, tmp_path):
        h = _fresh_harness(tmp_path, "pdiffunk")
        h.register(MethodAdapter("A", "pkg", lambda s, d, r, seed: {"J_E": 1.0}))
        rep = h.run_all([0.5], 1)
        assert h.paired_differences(rep, "A", "ZZZ", "J_E")["n_pairs"] == 0
