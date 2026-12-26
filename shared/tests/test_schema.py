"""Unit tests for shared/schema: V1-V11 dataset validator."""
from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile

import pytest

from shared.schema import DatasetError, load, SCHEMA_VERSION


def _write_dataset(root, tasks_rows, edges_rows, dags_rows=None, meta=None):
    os.makedirs(root, exist_ok=True)

    def w(name, rows, cols):
        with open(os.path.join(root, name), "w", newline="") as f:
            wc = csv.writer(f)
            wc.writerow(cols)
            wc.writerows(rows)

    w("dags.csv", dags_rows or [[1, 0, 0.0, 10.0, 2]],
      ["dag_id", "vehicle_id", "arrival_time_s", "deadline_s", "n_tasks"])
    w("tasks.csv", tasks_rows,
      ["dag_id", "task_id", "cycles", "in_bits", "out_bits"])
    w("edges.csv", edges_rows, ["dag_id", "src", "dst"])
    w("mobility.csv", [[0, 0, 1.0, 2.0]],
      ["vehicle_id", "slot", "x_m", "speed_mps"])
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump(meta or {
            "schema_version": SCHEMA_VERSION,
            "generator_seed": 1,
            "n_vehicles": 5,
            "pool_horizon_s": 10.0,
            "arrival_rate_per_vehicle": 1.0,
            "notes": "",
        }, f)


def _valid_meta():
    return {
        "schema_version": SCHEMA_VERSION,
        "generator_seed": 1,
        "n_vehicles": 5,
        "pool_horizon_s": 10.0,
        "arrival_rate_per_vehicle": 1.0,
        "notes": "",
    }


class TestValidLoad:
    def test_valid_dataset_loads(self, tmp_path):
        root = str(tmp_path / "valid")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0], [1, 2, 2.0, 1.0, 1.0]],
                       [[1, 1, 2]])
        ds = load(root)
        assert len(ds.dags) == 1
        assert len(ds.tasks) == 2
        assert len(ds.edges) == 1
        assert ds.n_vehicles() == 5

    def test_indexes_built(self, tmp_path):
        root = str(tmp_path / "indexed")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0], [1, 2, 2.0, 1.0, 1.0]],
                       [[1, 1, 2]])
        ds = load(root)
        assert 1 in ds.dags_by_id
        assert 1 in ds.tasks_by_dag and len(ds.tasks_by_dag[1]) == 2
        assert 1 in ds.edges_by_dag and len(ds.edges_by_dag[1]) == 1
        assert ds.dag_ids() == [1]


class TestRejections:
    def _write_and_expect_reject(self, tmp_path, tag, **kw):
        root = str(tmp_path / tag)
        _write_dataset(root, **kw)
        with pytest.raises(DatasetError):
            load(root)

    def test_duplicate_task_id_rejected(self, tmp_path):
        self._write_and_expect_reject(tmp_path, "dup_task",
                                      tasks_rows=[[1, 1, 1.0, 1.0, 1.0],
                                                  [1, 1, 2.0, 1.0, 1.0]],
                                      edges_rows=[[1, 1, 2]])

    def test_fractional_int_rejected(self, tmp_path):
        self._write_and_expect_reject(tmp_path, "frac_int",
                                      tasks_rows=[[1, 1.9, 1.0, 1.0, 1.0],
                                                  [1, 2, 2.0, 1.0, 1.0]],
                                      edges_rows=[[1, 1, 2]])

    def test_nan_cycles_rejected(self, tmp_path):
        root = str(tmp_path / "nan_cycles")
        _write_dataset(root, [[1, 1, float("nan"), 1.0, 1.0],
                              [1, 2, 2.0, 1.0, 1.0]],
                       [[1, 1, 2]])
        with pytest.raises(DatasetError):
            load(root)

    def test_inf_deadline_rejected(self, tmp_path):
        root = str(tmp_path / "inf_deadline")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0]], [[1, 1]],
                       dags_rows=[[1, 0, 0.0, float("inf"), 1]])
        with pytest.raises(DatasetError):
            load(root)

    def test_duplicate_edge_rejected(self, tmp_path):
        self._write_and_expect_reject(tmp_path, "dup_edge",
                                      tasks_rows=[[1, 1, 1.0, 1.0, 1.0],
                                                  [1, 2, 2.0, 1.0, 1.0]],
                                      edges_rows=[[1, 1, 2], [1, 1, 2]])

    def test_self_loop_edge_rejected(self, tmp_path):
        self._write_and_expect_reject(tmp_path, "self_loop",
                                      tasks_rows=[[1, 1, 1.0, 1.0, 1.0],
                                                  [1, 2, 2.0, 1.0, 1.0]],
                                      edges_rows=[[1, 1, 1]])

    def test_cycle_rejected(self, tmp_path):
        root = str(tmp_path / "cycle")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0], [1, 2, 2.0, 1.0, 1.0]],
                       [[1, 1, 2], [1, 2, 1]])
        with pytest.raises(DatasetError):
            load(root)

    def test_incomplete_meta_rejected(self, tmp_path):
        root = str(tmp_path / "incomplete_meta")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0]], [],
                       dags_rows=[[1, 0, 0.0, 10.0, 1]], meta={"n_vehicles": 5})
        with pytest.raises(DatasetError):
            load(root)

    def test_wrong_schema_version_rejected(self, tmp_path):
        meta = _valid_meta()
        meta["schema_version"] = "0.9"
        root = str(tmp_path / "wrong_version")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0]], [],
                       dags_rows=[[1, 0, 0.0, 10.0, 1]], meta=meta)
        with pytest.raises(DatasetError):
            load(root)

    def test_malformed_json_rejected(self, tmp_path):
        root = str(tmp_path / "bad_json")
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "meta.json"), "w") as f:
            f.write("{not json")
        for name, rows, cols in [
            ("dags.csv", [[1, 0, 0.0, 10.0, 1]],
             ["dag_id", "vehicle_id", "arrival_time_s", "deadline_s", "n_tasks"]),
            ("tasks.csv", [[1, 1, 1.0, 1.0, 1.0]],
             ["dag_id", "task_id", "cycles", "in_bits", "out_bits"]),
            ("edges.csv", [[1, 1]], ["dag_id", "src", "dst"]),
            ("mobility.csv", [[0, 0, 1.0, 2.0]],
             ["vehicle_id", "slot", "x_m", "speed_mps"]),
        ]:
            with open(os.path.join(root, name), "w", newline="") as f:
                wc = csv.writer(f)
                wc.writerow(cols)
                wc.writerows(rows)
        with pytest.raises(DatasetError):
            load(root)

    def test_missing_file_rejected(self, tmp_path):
        root = str(tmp_path / "missing")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0]], [[1, 1, 2]])
        os.remove(os.path.join(root, "edges.csv"))
        with pytest.raises(DatasetError):
            load(root)

    def test_nonexistent_dir_rejected(self, tmp_path):
        with pytest.raises(DatasetError):
            load(str(tmp_path / "does_not_exist"))


class TestMetaTypes:
    def test_meta_wrong_type_rejected(self, tmp_path):
        meta = _valid_meta()
        meta["n_vehicles"] = "five"  # should be int
        root = str(tmp_path / "meta_type")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0]], [],
                       dags_rows=[[1, 0, 0.0, 10.0, 1]], meta=meta)
        with pytest.raises(DatasetError):
            load(root)

    def test_meta_int_for_float_field_accepted(self, tmp_path):
        meta = _valid_meta()
        meta["pool_horizon_s"] = 10  # int accepted for float field
        root = str(tmp_path / "meta_int_float")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0]], [],
                       dags_rows=[[1, 0, 0.0, 10.0, 1]], meta=meta)
        ds = load(root)  # should not raise
        assert ds.meta["pool_horizon_s"] == 10

    def test_meta_bool_for_int_field_rejected(self, tmp_path):
        meta = _valid_meta()
        meta["generator_seed"] = True  # bool not accepted as int
        root = str(tmp_path / "meta_bool_int")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0]], [],
                       dags_rows=[[1, 0, 0.0, 10.0, 1]], meta=meta)
        with pytest.raises(DatasetError):
            load(root)

    def test_meta_nan_float_field_rejected(self, tmp_path):
        meta = _valid_meta()
        meta["pool_horizon_s"] = float("nan")  # NaN not finite
        root = str(tmp_path / "meta_nan")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0]], [],
                       dags_rows=[[1, 0, 0.0, 10.0, 1]], meta=meta)
        with pytest.raises(DatasetError):
            load(root)

    def test_meta_nvehicles_zero_rejected(self, tmp_path):
        meta = _valid_meta()
        meta["n_vehicles"] = 0
        root = str(tmp_path / "meta_zero_veh")
        _write_dataset(root, [[1, 1, 1.0, 1.0, 1.0]], [],
                       dags_rows=[[1, 0, 0.0, 10.0, 1]], meta=meta)
        with pytest.raises(DatasetError):
            load(root)
