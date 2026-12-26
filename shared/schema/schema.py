"""Shared ingestion schema + validator (zero-dependency: csv + json + numpy).

Drop-in ingestion contract shared by all packages (``cp-rbd``,
``sacra-pf``, ``vfc-offloading-rl``). A dataset that validates here loads
with **zero code changes** into any package.

SCHEMA (version 1.0):

    dags.csv      dag_id:int, vehicle_id:int, arrival_time_s:float,
                  deadline_s:float, n_tasks:int
    tasks.csv     dag_id:int, task_id:int, cycles:float(>0),
                  in_bits:float(>=0), out_bits:float(>=0)
    edges.csv     dag_id:int, src:int, dst:int        (src != dst, acyclic)
    mobility.csv  vehicle_id:int, slot:int(>=0), x_m:float, speed_mps:float
    meta.json     schema_version, generator_seed, n_vehicles,
                  pool_horizon_s, arrival_rate_per_vehicle, notes

Validation rules (all enforced on load; a violation raises DatasetError):

    V1  All five files present
    V2  Exact column names per table
    V3  Numeric columns coerce without error
    V4  dag_id unique in dags.csv and matches across tasks/edges
    V5  0 <= vehicle_id < n_vehicles
    V6  arrival_time_s >= 0, deadline_s > 0
    V7  n_tasks == row count for that dag_id in tasks.csv
    V8  cycles > 0, bits >= 0
    V9  Edge referential integrity + no self loops
    V10 Per-DAG acyclicity (Kahn's algorithm)
    V11 Mobility slots >= 0, finite values
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class DatasetError(ValueError):
    """Raised when a dataset violates the V1–V11 schema contract."""


# ---------------------------------------------------------------------------
# Table definitions
# ---------------------------------------------------------------------------
TABLE_COLUMNS: Dict[str, List[str]] = {
    "dags": ["dag_id", "vehicle_id", "arrival_time_s", "deadline_s", "n_tasks"],
    "tasks": ["dag_id", "task_id", "cycles", "in_bits", "out_bits"],
    "edges": ["dag_id", "src", "dst"],
    "mobility": ["vehicle_id", "slot", "x_m", "speed_mps"],
}

REQUIRED_FILES = list(TABLE_COLUMNS.keys()) + ["meta"]

# Schema contract version. Bump whenever the table/column/validation contract
# changes; recorded alongside each dataset via meta.json["schema_version"].
SCHEMA_VERSION = "1.0"

# meta.json fields that must be present and their expected types.
# meta.json fields that must be present and their expected types.
# Floats accept int values too (JSON numbers have no int/float distinction),
# but bools are never accepted as ints (isinstance(True, int) is True in Python).
META_SCHEMA: Dict[str, type | tuple] = {
    "schema_version": str,
    "generator_seed": int,
    "n_vehicles": int,
    "pool_horizon_s": (float, int),
    "arrival_rate_per_vehicle": (float, int),
    "notes": str,
}

# meta.json float-typed fields that must be finite (reject NaN / Inf).
META_FINITE_FLOAT_FIELDS = ["pool_horizon_s", "arrival_rate_per_vehicle"]

# Float columns that must be finite (reject NaN / Inf) after coercion.
FINITE_FLOAT_COLUMNS: Dict[str, List[str]] = {
    "dags": ["arrival_time_s", "deadline_s"],
    "tasks": ["cycles", "in_bits", "out_bits"],
    "mobility": ["x_m", "speed_mps"],
}


def _coerce_int(row: dict, col: str, context: str) -> int:
    """Strict integer coercion: reject non-integral numeric strings."""
    raw = row.get(col)
    if raw is None or str(raw).strip() == "":
        raise DatasetError(f"{context}: missing value for column {col!r}")
    text = str(raw).strip()
    try:
        f = float(text)
    except (ValueError, TypeError) as exc:
        raise DatasetError(
            f"{context}: column {col!r} value {raw!r} is not numeric"
        ) from exc
    if not f.is_integer():
        raise DatasetError(
            f"{context}: column {col!r} value {raw!r} is not an integer"
        )
    return int(f)


def _coerce_float(row: dict, col: str, context: str) -> float:
    """Strict float coercion: reject non-numeric values; finiteness checked by caller."""
    raw = row.get(col)
    if raw is None or str(raw).strip() == "":
        raise DatasetError(f"{context}: missing value for column {col!r}")
    text = str(raw).strip()
    try:
        return float(text)
    except (ValueError, TypeError) as exc:
        raise DatasetError(
            f"{context}: column {col!r} value {raw!r} is not numeric"
        ) from exc


def _check_meta_type(value: object, expected: type | tuple, key: str,
                     context: str) -> None:
    """Validate a single meta.json value against its expected type.

    Booleans are rejected for integer-typed fields. Int values are accepted
    for float-typed fields (JSON has no int/float distinction).
    """
    if isinstance(value, bool):
        raise DatasetError(
            f"{context}: meta.json key {key!r} must be {expected}, got bool"
        )
    if isinstance(expected, tuple):
        if not any(isinstance(value, t) for t in expected):
            raise DatasetError(
                f"{context}: meta.json key {key!r} must be one of "
                f"{expected}, got {type(value).__name__}"
            )
    elif not isinstance(value, expected):
        raise DatasetError(
            f"{context}: meta.json key {key!r} must be {expected.__name__}, "
            f"got {type(value).__name__}"
        )


def _validate_meta(meta: object, context: str) -> dict:
    """Validate meta.json structure; return the parsed dict or raise DatasetError."""
    if not isinstance(meta, dict):
        raise DatasetError(f"{context}: meta.json must contain a JSON object")
    missing = [k for k in META_SCHEMA if k not in meta]
    if missing:
        raise DatasetError(f"{context}: meta.json missing keys: {', '.join(missing)}")
    for k, typ in META_SCHEMA.items():
        _check_meta_type(meta[k], typ, k, context)
    # Finiteness check on meta float fields
    for k in META_FINITE_FLOAT_FIELDS:
        v = meta[k]
        if isinstance(v, (int, float)) and not np.isfinite(float(v)):
            raise DatasetError(
                f"{context}: meta.json key {k!r} value {v!r} is not finite"
            )
    if meta["schema_version"] != SCHEMA_VERSION:
        raise DatasetError(
            f"{context}: meta.json schema_version {meta['schema_version']!r} != "
            f"expected {SCHEMA_VERSION!r}"
        )
    if int(meta["n_vehicles"]) <= 0:
        raise DatasetError(
            f"{context}: meta.json n_vehicles must be > 0, got {meta['n_vehicles']}"
        )
    return meta


@dataclass
class Dataset:
    """A validated V1–V11 dataset, ready for any package to consume."""

    dags: List[dict]                      # one row per DAG
    tasks: List[dict]                     # one row per subtask
    edges: List[dict]                     # one row per dependency edge
    mobility: List[dict]                  # one row per vehicle-slot
    meta: dict                            # meta.json contents
    path: Path                            # directory the dataset was loaded from

    # convenience indexes built after validation
    dags_by_id: Dict[int, dict] = field(default_factory=dict)
    tasks_by_dag: Dict[int, List[dict]] = field(default_factory=dict)
    edges_by_dag: Dict[int, List[dict]] = field(default_factory=dict)
    mobility_by_vehicle: Dict[int, List[dict]] = field(default_factory=dict)

    def n_vehicles(self) -> int:
        return int(self.meta.get("n_vehicles", 0))

    def dag_ids(self) -> List[int]:
        return sorted(self.dags_by_id.keys())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> List[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _coerce_row(row: dict, spec: Dict[str, type], context: str) -> dict:
    """Coerce a CSV row with strict int/float typing.

    Integer columns reject fractional values (e.g. ``1.9``); float columns
    accept any numeric value (finiteness is enforced separately).
    """
    out: Dict[str, object] = {}
    for col, typ in spec.items():
        if typ is int:
            out[col] = _coerce_int(row, col, context)
        else:
            out[col] = _coerce_float(row, col, context)
    return out


def _assert_finite(table: str, coerced: List[dict], context: str) -> None:
    """Reject NaN / Inf in finite float columns (V11-equivalent for all tables)."""
    for col in FINITE_FLOAT_COLUMNS.get(table, []):
        for row in coerced:
            v = row[col]
            if not np.isfinite(v):
                raise DatasetError(
                    f"{context}: column {col!r} value {v!r} is not finite"
                )


def _kahn_acyclic(nodes: List[int], adj: Dict[int, List[int]]) -> bool:
    """Return True if the directed graph (nodes, adj) is acyclic."""
    indeg = {n: 0 for n in nodes}
    for u in nodes:
        for v in adj.get(u, []):
            indeg[v] = indeg.get(v, 0) + 1
    queue = [n for n in nodes if indeg[n] == 0]
    visited = 0
    while queue:
        u = queue.pop()
        visited += 1
        for v in adj.get(u, []):
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return visited == len(nodes)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
def load(path: str | Path) -> Dataset:
    """Load and validate a V1–V11 dataset from *path* (a directory)."""
    root = Path(path)
    if not root.is_dir():
        raise DatasetError(f"dataset directory not found: {root}")

    # V1 — all files present
    missing = [f for f in REQUIRED_FILES if not (root / f"{f}.csv").exists()
               and f != "meta"]
    if not (root / "meta.json").exists():
        missing.append("meta.json")
    if missing:
        raise DatasetError(
            f"V1: missing files in {root}: {', '.join(missing)}"
        )

    raw: Dict[str, List[dict]] = {}
    for table, cols in TABLE_COLUMNS.items():
        # V2 — exact column names
        try:
            with open(root / f"{table}.csv", newline="") as fh:
                reader = csv.reader(fh)
                header = next(reader, None)
        except OSError as exc:
            raise DatasetError(
                f"V1: cannot read {table}.csv in {root}: {exc}"
            ) from exc
        if header is None:
            raise DatasetError(f"V2: {table}.csv has no header row")
        if [c.strip() for c in header] != cols:
            raise DatasetError(
                f"V2: {table}.csv columns {header} != expected {cols}"
            )
        try:
            raw[table] = _read_csv(root / f"{table}.csv")
        except OSError as exc:
            raise DatasetError(
                f"V1: cannot read {table}.csv in {root}: {exc}"
            ) from exc

    try:
        with open(root / "meta.json") as fh:
            meta = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(
            f"V1: cannot read/parse meta.json in {root}: {exc}"
        ) from exc

    meta = _validate_meta(meta, f"meta.json in {root}")
    n_vehicles = int(meta["n_vehicles"])

    # Coerce & validate per table
    coerced: Dict[str, List[dict]] = {}
    specs = {
        "dags": {"dag_id": int, "vehicle_id": int,
                 "arrival_time_s": float, "deadline_s": float,
                 "n_tasks": int},
        "tasks": {"dag_id": int, "task_id": int,
                  "cycles": float, "in_bits": float, "out_bits": float},
        "edges": {"dag_id": int, "src": int, "dst": int},
        "mobility": {"vehicle_id": int, "slot": int,
                     "x_m": float, "speed_mps": float},
    }
    for table, spec in specs.items():
        coerced[table] = [
            _coerce_row(row, spec, f"{table}.csv row {i}") for i, row
            in enumerate(raw[table])
        ]
        _assert_finite(table, coerced[table], f"{table}.csv")

    dags = coerced["dags"]
    tasks = coerced["tasks"]
    edges = coerced["edges"]
    mobility = coerced["mobility"]

    dag_ids = [d["dag_id"] for d in dags]

    # V4 — dag_id unique & matches across tables
    if len(dag_ids) != len(set(dag_ids)):
        raise DatasetError("V4: dag_id is not unique in dags.csv")
    dag_id_set = set(dag_ids)

    for t in tasks:
        if t["dag_id"] not in dag_id_set:
            raise DatasetError(
                f"V4: tasks.csv references unknown dag_id {t['dag_id']}"
            )
    for e in edges:
        if e["dag_id"] not in dag_id_set:
            raise DatasetError(
                f"V4: edges.csv references unknown dag_id {e['dag_id']}"
            )

    # V4b — (dag_id, task_id) unique within tasks.csv
    task_id_pairs = [(t["dag_id"], t["task_id"]) for t in tasks]
    if len(task_id_pairs) != len(set(task_id_pairs)):
        raise DatasetError(
            "V4b: (dag_id, task_id) is not unique in tasks.csv"
        )

    # V5 — vehicle_id range
    for d in dags:
        if not (0 <= d["vehicle_id"] < n_vehicles):
            raise DatasetError(
                f"V5: vehicle_id {d['vehicle_id']} out of range "
                f"[0, {n_vehicles})"
            )
    for m in mobility:
        if not (0 <= m["vehicle_id"] < n_vehicles):
            raise DatasetError(
                f"V5: mobility vehicle_id {m['vehicle_id']} out of range"
            )

    # V6 — arrival / deadline
    for d in dags:
        if d["arrival_time_s"] < 0:
            raise DatasetError(
                f"V6: dag {d['dag_id']} arrival_time_s < 0"
            )
        if d["deadline_s"] <= 0:
            raise DatasetError(
                f"V6: dag {d['dag_id']} deadline_s <= 0"
            )

    # V7 — n_tasks matches tasks.csv rows
    task_counts: Dict[int, int] = {}
    for t in tasks:
        task_counts[t["dag_id"]] = task_counts.get(t["dag_id"], 0) + 1
    for d in dags:
        if task_counts.get(d["dag_id"], 0) != d["n_tasks"]:
            raise DatasetError(
                f"V7: dag {d['dag_id']} n_tasks={d['n_tasks']} != "
                f"tasks rows={task_counts.get(d['dag_id'], 0)}"
            )

    # V8 — cycles > 0, bits >= 0
    for t in tasks:
        if t["cycles"] <= 0:
            raise DatasetError(
                f"V8: task {t['task_id']} cycles <= 0"
            )
        if t["in_bits"] < 0 or t["out_bits"] < 0:
            raise DatasetError(
                f"V8: task {t['task_id']} bits < 0"
            )

    # V9 — edge referential integrity + no self loops
    task_ids: Dict[int, set] = {}
    for t in tasks:
        task_ids.setdefault(t["dag_id"], set()).add(t["task_id"])
    seen_edges: set = set()
    for e in edges:
        if e["src"] == e["dst"]:
            raise DatasetError(
                f"V9: self-loop edge in dag {e['dag_id']}"
            )
        edge_key = (e["dag_id"], e["src"], e["dst"])
        if edge_key in seen_edges:
            raise DatasetError(
                f"V9: duplicate edge {edge_key} in dag {e['dag_id']}"
            )
        seen_edges.add(edge_key)
        if e["src"] not in task_ids.get(e["dag_id"], set()) \
                or e["dst"] not in task_ids.get(e["dag_id"], set()):
            raise DatasetError(
                f"V9: edge references unknown task in dag {e['dag_id']}"
            )

    # V10 — per-DAG acyclicity
    adj_by_dag: Dict[int, Dict[int, List[int]]] = {}
    for e in edges:
        adj_by_dag.setdefault(e["dag_id"], {}).setdefault(e["src"], []).append(
            e["dst"]
        )
    nodes_by_dag: Dict[int, List[int]] = {}
    for t in tasks:
        nodes_by_dag.setdefault(t["dag_id"], []).append(t["task_id"])
    for did, nodes in nodes_by_dag.items():
        if not _kahn_acyclic(nodes, adj_by_dag.get(did, {})):
            raise DatasetError(f"V10: dag {did} contains a cycle")

    # V11 — mobility slots >= 0, finite
    for m in mobility:
        if m["slot"] < 0:
            raise DatasetError(
                f"V11: mobility slot {m['slot']} < 0"
            )
        if not (np.isfinite(m["x_m"]) and np.isfinite(m["speed_mps"])):
            raise DatasetError(
                f"V11: mobility non-finite x_m/speed_mps for vehicle "
                f"{m['vehicle_id']}"
            )

    # Build indexes
    dags_by_id = {d["dag_id"]: d for d in dags}
    tasks_by_dag: Dict[int, List[dict]] = {}
    for t in tasks:
        tasks_by_dag.setdefault(t["dag_id"], []).append(t)
    edges_by_dag: Dict[int, List[dict]] = {}
    for e in edges:
        edges_by_dag.setdefault(e["dag_id"], []).append(e)
    mobility_by_vehicle: Dict[int, List[dict]] = {}
    for m in mobility:
        mobility_by_vehicle.setdefault(m["vehicle_id"], []).append(m)

    return Dataset(
        dags=dags,
        tasks=tasks,
        edges=edges,
        mobility=mobility,
        meta=meta,
        path=root,
        dags_by_id=dags_by_id,
        tasks_by_dag=tasks_by_dag,
        edges_by_dag=edges_by_dag,
        mobility_by_vehicle=mobility_by_vehicle,
    )


__all__ = ["Dataset", "DatasetError", "load", "TABLE_COLUMNS", "REQUIRED_FILES"]
