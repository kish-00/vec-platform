"""Documented ingestion schema + validator (zero-dependency: csv + numpy).

SCHEMA (version 1.0) -- drop-in contract for the client's real dataset:

  dags.csv      dag_id:int, vehicle_id:int, arrival_time_s:float,
                deadline_s:float, n_tasks:int
  tasks.csv     dag_id:int, task_id:int, cycles:float(>0),
                in_bits:float(>=0), out_bits:float(>=0)
  edges.csv     dag_id:int, src:int, dst:int        (src != dst, acyclic)
  mobility.csv  vehicle_id:int, slot:int(>=0), x_m:float, speed_mps:float
  meta.json     schema_version, generator_seed, n_vehicles, pool_horizon_s,
                arrival_rate_per_vehicle, notes

Validation rules (all enforced on load; a violation aborts with a report):
  V1 files present; V2 exact column names; V3 numeric coercibility;
  V4 dag_id unique & matches across tables; V5 0 <= vehicle_id < n_vehicles;
  V6 arrival_time_s >= 0, deadline_s > 0; V7 n_tasks == rows in tasks.csv;
  V8 cycles > 0, bits >= 0; V9 edge referential integrity + no self loops;
  V10 per-dag acyclicity (Kahn); V11 mobility slots >= 0, finite values.

Parquet: optional. The core stack is pure NumPy; if pandas+pyarrow are
installed at the deployment site, `load_table` transparently accepts
.parquet files with identical columns (documented, not required).
"""
import csv
import json
import math
import os
from dataclasses import dataclass, field

SCHEMA_VERSION = "1.0"
TABLES = ("dags", "tasks", "edges", "mobility")
COLUMNS = {
    "dags": ["dag_id", "vehicle_id", "arrival_time_s", "deadline_s", "n_tasks"],
    "tasks": ["dag_id", "task_id", "cycles", "in_bits", "out_bits"],
    "edges": ["dag_id", "src", "dst"],
    "mobility": ["vehicle_id", "slot", "x_m", "speed_mps"],
}
INT_COLS = {"dag_id", "vehicle_id", "task_id", "src", "dst", "slot", "n_tasks"}


class SchemaError(ValueError):
    pass


def _read_csv(path: str) -> list:
    with open(path, newline="") as f:
        rdr = csv.reader(f)
        header = next(rdr, None)
        if header is None:
            raise SchemaError(f"empty file: {path}")
        return [header] + [row for row in rdr if row]


def _load_table(path: str) -> list:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return _read_csv(path)
    if ext == ".parquet":
        try:
            import pandas as pd          # optional, documented
        except ImportError as e:
            raise SchemaError("Parquet support requires pandas; core stack "
                              "is pure NumPy -- export the dataset as CSV.") from e
        df = pd.read_parquet(path)
        return [list(df.columns)] + df.astype(object).values.tolist()
    raise SchemaError(f"unsupported table format: {path}")


@dataclass
class Dataset:
    root: str
    dags: list = field(default_factory=list)      # list of dicts
    tasks: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    mobility: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    report: list = field(default_factory=list)

    @property
    def n_dags(self) -> int:
        return len(self.dags)

    def tasks_by_dag(self) -> dict:
        out = {}
        for t in self.tasks:
            out.setdefault(t["dag_id"], []).append(t)
        return out

    def edges_by_dag(self) -> dict:
        out = {}
        for e in self.edges:
            out.setdefault(e["dag_id"], []).append((e["src"], e["dst"]))
        return out


def validate_dir(root: str, n_vehicles_expected: int | None = None) -> Dataset:
    """Load + validate a dataset directory. Raises SchemaError on violation."""
    ds = Dataset(root=root)
    rep = ds.report
    # V1 -- presence
    for name in TABLES:
        p_csv = os.path.join(root, f"{name}.csv")
        p_pq = os.path.join(root, f"{name}.parquet")
        if not (os.path.exists(p_csv) or os.path.exists(p_pq)):
            raise SchemaError(f"[V1] missing table file for '{name}' in {root}")
    mp = os.path.join(root, "meta.json")
    ds.meta = json.load(open(mp)) if os.path.exists(mp) else {}
    rep.append("V1 ok: all table files present")

    n_veh = n_vehicles_expected or int(ds.meta.get("n_vehicles", 10**9))

    for name in TABLES:
        path = (os.path.join(root, f"{name}.csv")
                if os.path.exists(os.path.join(root, f"{name}.csv"))
                else os.path.join(root, f"{name}.parquet"))
        rows = _load_table(path)
        header, body = rows[0], rows[1:]
        # V2 -- exact columns
        if [h.strip() for h in header] != COLUMNS[name]:
            raise SchemaError(f"[V2] '{name}' columns {header} != "
                              f"{COLUMNS[name]}")
        out = []
        for ln, row in enumerate(body, start=2):
            if len(row) != len(header):
                raise SchemaError(f"[V2] {name} line {ln}: wrong arity")
            rec = {}
            for col, raw in zip(header, row):
                raw = raw.strip()
                if col in INT_COLS:
                    try:
                        rec[col] = int(float(raw))
                    except ValueError:
                        raise SchemaError(f"[V3] {name} line {ln}: "
                                          f"{col}='{raw}' not integer")
                else:
                    try:
                        rec[col] = float(raw)
                    except ValueError:
                        raise SchemaError(f"[V3] {name} line {ln}: "
                                          f"{col}='{raw}' not float")
                    if not math.isfinite(rec[col]):
                        raise SchemaError(f"[V3] {name} line {ln}: "
                                          f"{col} not finite")
            out.append(rec)
        setattr(ds, name, out)
        rep.append(f"V2/V3 ok: {name}: {len(out)} rows")

    # V4 -- dag ids
    dag_ids = [d["dag_id"] for d in ds.dags]
    if len(set(dag_ids)) != len(dag_ids):
        raise SchemaError("[V4] duplicate dag_id in dags.csv")
    dag_set = set(dag_ids)
    for t in ds.tasks:
        if t["dag_id"] not in dag_set:
            raise SchemaError(f"[V4] tasks.csv references unknown dag_id "
                              f"{t['dag_id']}")
    for e in ds.edges:
        if e["dag_id"] not in dag_set:
            raise SchemaError(f"[V4] edges.csv references unknown dag_id "
                              f"{e['dag_id']}")
    rep.append("V4 ok: dag ids unique and consistent")

    # V5, V6
    for d in ds.dags:
        if not (0 <= d["vehicle_id"] < n_veh):
            raise SchemaError(f"[V5] dag {d['dag_id']}: vehicle_id "
                              f"{d['vehicle_id']} out of range")
        if d["arrival_time_s"] < 0:
            raise SchemaError(f"[V6] dag {d['dag_id']}: negative arrival")
        if d["deadline_s"] <= 0:
            raise SchemaError(f"[V6] dag {d['dag_id']}: deadline must be > 0")
    rep.append("V5/V6 ok: vehicle range and arrival/deadline domains")

    # V7, V8
    tcount = {}
    for t in ds.tasks:
        if t["cycles"] <= 0:
            raise SchemaError(f"[V8] dag {t['dag_id']} task {t['task_id']}: "
                              f"cycles must be > 0")
        if t["in_bits"] < 0 or t["out_bits"] < 0:
            raise SchemaError(f"[V8] dag {t['dag_id']} task {t['task_id']}: "
                              f"bits must be >= 0")
        tcount[t["dag_id"]] = tcount.get(t["dag_id"], 0) + 1
    for d in ds.dags:
        if tcount.get(d["dag_id"], 0) != d["n_tasks"]:
            raise SchemaError(f"[V7] dag {d['dag_id']}: n_tasks="
                              f"{d['n_tasks']} but {tcount.get(d['dag_id'], 0)} "
                              f"task rows")
    rep.append("V7/V8 ok: task counts and numeric domains")

    # V9, V10
    e_by_dag = ds.edges_by_dag()
    tids = {}
    for t in ds.tasks:
        tids.setdefault(t["dag_id"], set()).add(t["task_id"])
    for dg, elist in e_by_dag.items():
        ids = tids.get(dg, set())
        children, parents = {}, {}
        for s, t in elist:
            if s == t:
                raise SchemaError(f"[V9] dag {dg}: self loop {s}->{t}")
            if s not in ids or t not in ids:
                raise SchemaError(f"[V9] dag {dg}: edge {s}->{t} references "
                                  f"unknown task_id")
            children.setdefault(s, []).append(t)
            parents.setdefault(t, []).append(s)
        indeg = {i: len(parents.get(i, ())) for i in ids}
        q = [i for i in ids if indeg[i] == 0]
        seen = 0
        while q:
            u = q.pop()
            seen += 1
            for c in children.get(u, ()):
                indeg[c] -= 1
                if indeg[c] == 0:
                    q.append(c)
        if seen != len(ids):
            raise SchemaError(f"[V10] dag {dg}: cycle detected")
    rep.append("V9/V10 ok: edge integrity and acyclicity")

    # V11
    for m in ds.mobility:
        if not (0 <= m["vehicle_id"] < n_veh):
            raise SchemaError(f"[V11] mobility vehicle_id out of range")
        if m["slot"] < 0:
            raise SchemaError(f"[V11] mobility negative slot")
    rep.append("V11 ok: mobility domains")
    return ds
