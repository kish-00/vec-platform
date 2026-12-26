"""Dataset ingestion: validated Dataset -> Workflow objects + episode pools.

The experiment runner samples per-episode arrival streams from the reference
pool (or the client's real dataset -- identical interface):
  - vehicles restricted to [0, density);
  - arrivals restricted to the episode horizon;
  - a seeded random subset sized density * rate * horizon (documented);
  - jittered arrival times per replication (stochastic repetitions).
"""
import numpy as np

from ..config import SystemConfig
from ..core.dag import make_workflow
from .schema import validate_dir, Dataset


def build_workflow(dag_row, tasks, edges, wid=None) -> "Workflow":
    tid_map = {t["task_id"]: t for t in tasks}
    n = len(tasks)
    cycles = [0.0] * n
    inb, outb = [0.0] * n, [0.0] * n
    for t in tasks:
        cycles[t["task_id"]] = t["cycles"]
        inb[t["task_id"]] = t["in_bits"]
        outb[t["task_id"]] = t["out_bits"]
    # entry/exit inputs: dataset rows carry per-task in/out bits; the entry
    # tasks (no parents) use in_bits, exits sum out_bits (same convention as
    # the generator).
    idx = {t["task_id"]: k for k, t in enumerate(sorted(tasks,
                                                        key=lambda x: x["task_id"]))}
    parents = {k: [] for k in range(n)}
    children = {k: [] for k in range(n)}
    edges_ = []
    for e in edges:
        s, t = (e["src"], e["dst"]) if isinstance(e, dict) else (e[0], e[1])
        i, j = idx[s], idx[t]
        edges_.append((i, j))
        children[i].append(j)
        parents[j].append(i)
    n_entry = sum(1 for k in range(n) if not parents[k])
    n_exit = sum(1 for k in range(n) if not children[k])
    for k in range(n):
        if not parents[k]:
            inb[k] = inb[k] or 0.0
        if not children[k]:
            outb[k] = outb[k] / max(1, n_exit) if n_exit else outb[k]
    wf = make_workflow(wid if wid is not None else dag_row["dag_id"],
                       dag_row["vehicle_id"], dag_row["arrival_time_s"],
                       cycles, edges_, 0.0, 0.0, dag_row["deadline_s"])
    # attach dataset-provided per-task bits (entry inputs / exit outputs)
    for k, t in enumerate(sorted(tasks, key=lambda x: x["task_id"])):
        wf.tasks[k].in_bits = inb[k]
        wf.tasks[k].out_bits = outb[k]
    wf.input_bits = sum(wf.tasks[k].in_bits for k in range(n) if not wf.parents[k])
    wf.output_bits = sum(wf.tasks[k].out_bits for k in range(n) if not wf.children[k])
    return wf


def load_workflows(ds: Dataset, max_arrival: float | None = None) -> list:
    tb, eb = ds.tasks_by_dag(), ds.edges_by_dag()
    out = []
    for d in ds.dags:
        if max_arrival is not None and d["arrival_time_s"] > max_arrival:
            continue
        out.append(build_workflow(d, tb[d["dag_id"]], eb.get(d["dag_id"], [])))
    return out


class EpisodeSampler:
    """Seeded per-episode arrival sampler from a validated dataset pool."""

    def __init__(self, ds: Dataset, cfg: SystemConfig):
        self.cfg = cfg
        self.pool = load_workflows(ds, max_arrival=cfg.horizon_slots * cfg.slot_s)
        self.by_vehicle = {}
        for wf in self.pool:
            self.by_vehicle.setdefault(wf.vehicle_id, []).append(wf)

    def sample_episode(self, density: int, rng) -> list:
        """~density * rate * horizon arrivals, vehicles < density."""
        target = int(round(density * self.cfg.arrival_rate_per_veh
                           * self.cfg.horizon_slots * self.cfg.slot_s))
        target = max(target, 1)
        cand = []
        for v in range(density):
            cand.extend(self.by_vehicle.get(v, []))
        if not cand:
            return []
        take = min(target, len(cand))
        idx = rng.choice(len(cand), size=take, replace=False)
        jitter = rng.normal(0.0, 0.3, size=take)
        eps = []
        for k, i in enumerate(idx.tolist()):
            src = cand[i]
            t = float(np.clip(src.arrival + jitter[k], 0.0,
                              self.cfg.horizon_slots * self.cfg.slot_s - 0.5))
            wf = make_workflow(src.wid, src.vehicle_id, t,
                               [src.tasks[k2].cycles for k2 in src.topo],
                               list(src.edges), 0.0, 0.0, src.deadline_rel)
            for k2 in src.topo:
                wf.tasks[k2].in_bits = src.tasks[k2].in_bits
                wf.tasks[k2].out_bits = src.tasks[k2].out_bits
            wf.input_bits = src.input_bits
            wf.output_bits = src.output_bits
            wf.crit_set = src.crit_set
            eps.append(wf)
        return sorted(eps, key=lambda w: w.arrival)
