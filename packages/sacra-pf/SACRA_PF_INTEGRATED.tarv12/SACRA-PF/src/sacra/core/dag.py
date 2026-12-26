"""DAG workload model (paper §III-A).

A workflow (vehicle application) is a DAG of tasks with:
  - per-task compute cycles c_k, input bits b_in(k), output bits b_out(k)
  - dependency edges (i -> j) with j requiring i's output
  - arrival time a and relative deadline D (Eq. context: §III-A)

Equation/code map:
  Eq.(4)  phase constraints z_j >= z_i         -> sacra.core.topology (uses depths)
  Eq.(7)  compute duration tau_k = c_k / f_k   -> sacra.core.compute
"""
from dataclasses import dataclass, field
import numpy as np

from ..config import SystemConfig


@dataclass
class Task:
    tid: int
    cycles: float          # c_k [cycles]
    in_bits: float         # input data if task has no parents [bits]
    out_bits: float        # produced output data [bits]
    depth: int = 0         # longest-path depth (layer index)


@dataclass
class Workflow:
    wid: int
    vehicle_id: int
    arrival: float                        # a  [s]
    deadline_rel: float                   # D  [s]
    tasks: dict                           # tid -> Task
    edges: list                           # (i, j) with i,j task ids
    parents: dict                         # tid -> [parent tids]
    children: dict                        # tid -> [child tids]
    topo: list                            # topological order of tids
    depths: dict                          # tid -> depth
    deadline_abs: float = 0.0
    # cached aggregates
    total_cycles: float = 0.0
    input_bits: float = 0.0               # entry-task inputs (uploaded for MEC route)
    output_bits: float = 0.0              # exit-task outputs (downloaded)
    crit_set: frozenset = frozenset()     # critical-path task ids (by cycles)

    def __post_init__(self):
        self.deadline_abs = self.arrival + self.deadline_rel

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    def level_lists(self) -> list:
        """Tasks grouped by depth level, ascending (used for handover cuts)."""
        lv = {}
        for t in self.topo:
            lv.setdefault(self.depths[t], []).append(t)
        return [lv[d] for d in sorted(lv)]


def critical_set_by_cycles(wf: Workflow) -> frozenset:
    """Longest (cycles-weighted) path DAG -> set of task ids on it."""
    if not wf.topo:
        return frozenset()
    best = {t: wf.tasks[t].cycles for t in wf.topo}
    prev = {t: None for t in wf.topo}
    for t in wf.topo:                       # topo order -> DP relaxation
        for c in wf.children.get(t, ()):
            cand = best[t] + wf.tasks[c].cycles
            if cand > best[c]:
                best[c] = cand
                prev[c] = t
    end = max(wf.topo, key=lambda t: best[t])
    path, cur = [], end
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    return frozenset(path)


def make_workflow(wid, vehicle_id, arrival, cycles_list, edges, in_bits_entry,
                  out_bits_exit, deadline_rel) -> Workflow:
    n = len(cycles_list)
    tasks = {k: Task(k, float(cycles_list[k]), 0.0, 0.0) for k in range(n)}
    parents = {k: [] for k in range(n)}
    children = {k: [] for k in range(n)}
    for i, j in edges:
        children[i].append(j)
        parents[j].append(i)
    # Kahn topological sort
    indeg = {k: len(parents[k]) for k in range(n)}
    topo, queue = [], [k for k in range(n) if indeg[k] == 0]
    depth = {k: 0 for k in range(n)}
    while queue:
        t = queue.pop(0)
        topo.append(t)
        for c in children[t]:
            depth[c] = max(depth[c], depth[t] + 1)
            indeg[c] -= 1
            if indeg[c] == 0:
                queue.append(c)
    if len(topo) != n:
        raise ValueError("workflow DAG contains a cycle")
    for k in range(n):
        tasks[k].depth = depth[k]
        if not parents[k]:
            tasks[k].in_bits = float(in_bits_entry)
        if not children[k]:
            tasks[k].out_bits = float(out_bits_exit) / max(1, sum(1 for x in range(n) if not children[x]))
    wf = Workflow(wid=wid, vehicle_id=vehicle_id, arrival=float(arrival),
                  deadline_rel=float(deadline_rel), tasks=tasks, edges=list(edges),
                  parents=parents, children=children, topo=topo, depths=depth)
    wf.total_cycles = sum(t.cycles for t in tasks.values())
    wf.input_bits = sum(t.in_bits for t in tasks.values())
    wf.output_bits = sum(t.out_bits for t in tasks.values())
    wf.crit_set = critical_set_by_cycles(wf)
    return wf


def deadline_from_slack(cycles_list, edges, cfg: SystemConfig, rng, arrival) -> float:
    """Relative deadline D = slack * critical-path estimate at reference speed."""
    n = len(cycles_list)
    parents = {k: [] for k in range(n)}
    children = {k: [] for k in range(n)}
    for i, j in edges:
        children[i].append(j)
        parents[j].append(i)
    indeg = {k: len(parents[k]) for k in range(n)}
    q = [k for k in range(n) if indeg[k] == 0]
    cp = {k: cycles_list[k] / cfg.ref_speed_hz for k in q}
    while q:
        t = q.pop(0)
        for c in children[t]:
            cp[c] = max(cp.get(c, 0.0), cp[t] + cycles_list[c] / cfg.ref_speed_hz)
            indeg[c] -= 1
            if indeg[c] == 0:
                q.append(c)
    cp_est = max(cp.values())
    slack = rng.uniform(*cfg.deadline_slack_range)
    return slack * (cp_est + 0.35)     # +0.35 s: expected one-hop comm allowance


def random_workflow(rng, wid, vehicle_id, arrival, cfg: SystemConfig) -> Workflow:
    """Random layered DAG, 6-8 tasks, edges only between adjacent layers."""
    n = int(rng.integers(cfg.dag_min_tasks, cfg.dag_max_tasks + 1))
    n_layers = int(np.clip(int(rng.integers(3, 5)), 2, n))
    pool_cuts = np.arange(1, n)
    cuts = sorted(rng.choice(pool_cuts, size=n_layers - 1, replace=False).tolist())
    layer_of = np.zeros(n, dtype=int)
    for ci in cuts:
        for k in range(ci, n):
            layer_of[k] += 1
    cycles = rng.uniform(0.2e9, 2.0e9, size=n)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if layer_of[j] == layer_of[i] + 1 and rng.random() < 0.55:
                edges.append((i, j))
    if not edges:
        edges = [(0, n - 1)]
    # every non-entry task needs a parent, every non-exit a child
    have_par = {j for _, j in edges}
    have_child = {i for i, _ in edges}
    for j in range(1, n):                       # task 0 is always an entry task
        if j not in have_par:
            cands = [i for i in range(n) if layer_of[i] == layer_of[j] - 1] or \
                    [i for i in range(n) if i < j]
            edges.append((int(rng.choice(cands)), j))
    in_bits = float(rng.uniform(4.0e5, 1.2e6))
    out_bits = float(rng.uniform(1.5e5, 5.0e5))
    D = deadline_from_slack(cycles.tolist(), edges, cfg, rng, arrival)
    return make_workflow(wid, vehicle_id, arrival, cycles.tolist(), edges,
                         in_bits, out_bits, D)
