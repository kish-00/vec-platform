"""
dag_generator.py
================
A compact, dependency-free reimplementation of the DAGGEN random DAG
generator tuned for vehicular offloading workloads.

Parameters mirror the original DAGGEN knobs:
    * N          - number of subtasks
    * fatness    - 0..1, controls how "wide" vs "deep" the DAG is
    * density    - 0..1, edge probability between topologically-ordered layers
    * ccr        - communication-to-computation ratio; scales D vs C

The generator first builds a random topological "jump" sequence (each new
node links to floor(jump) random earlier nodes), then assigns each subtask
random CPU cycles and data sizes within configurable ranges.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from config import SimConfig
from task import DAG, Subtask


def _gen_jump(n: int, fat: float, rng: np.random.Generator) -> List[int]:
    """DAGGEN-style jump sequence: number of parents per node."""
    # Mean jump increases with fatness (fatter -> fewer layers -> more parents).
    mean_jump = 1 + fat * (n - 1)
    jumps = []
    for i in range(n):
        if i == 0:
            jumps.append(0)
            continue
        # Random integer in [1, min(i, ceil(mean_jump))]
        hi = max(1, min(i, int(np.ceil(mean_jump))))
        jumps.append(int(rng.integers(1, hi + 1)))
    return jumps


def generate_dag(cfg: SimConfig,
                 vid: int,
                 dag_id: int,
                 rng: np.random.Generator,
                 N: int = None,
                 D_max_override: float = None) -> DAG:
    """Generate a single random DAG.

    Parameters
    ----------
    cfg          : SimConfig
    vid          : owning vehicle id
    dag_id       : per-vehicle application index
    rng          : numpy Generator
    N            : override N (else use cfg.N_subtasks)
    D_max_override : override max input data size (Mbits) - for D-sweep
    """
    N = N if N is not None else cfg.N_subtasks
    D_max = D_max_override if D_max_override is not None else cfg.D_max_Mbits
    D_min = cfg.D_min_Mbits

    # 1) Jump sequence (DAGGEN style)
    jumps = _gen_jump(N, cfg.dag_fatness, rng)

    # 2) Assign parents per node; ensure single entry, single exit (add virtual)
    subtasks: List[Subtask] = []
    edges: List[Tuple[int, int]] = []
    for i in range(N):
        parents_i: List[int] = []
        if i > 0 and jumps[i] > 0:
            # Pick jumps[i] distinct ancestors from [0, i)
            parents_i = list(rng.choice(i, size=min(jumps[i], i), replace=False))
        C = rng.uniform(cfg.C_min_Mc, cfg.C_max_Mc)
        D_in = rng.uniform(D_min, D_max)
        D_out = D_in * cfg.out_data_ratio
        st = Subtask(sid=i, C=C, D_in=D_in, D_out=D_out,
                     parents=parents_i, children=[])
        subtasks.append(st)
        for p in parents_i:
            edges.append((p, i))
            subtasks[p].children.append(i)

    # Make sure there's a single exit node: if multiple exits, link them to the
    # last node (acts as sink).
    exits = [i for i, s in enumerate(subtasks) if not s.children]
    if len(exits) > 1:
        sink = exits[-1]
        for e in exits[:-1]:
            edges.append((e, sink))
            subtasks[e].children.append(sink)
            subtasks[sink].parents.append(e)

    # 3) Scale CCR: tweak D_in so that avg comm / avg comp matches ccr.
    #    avg comp time (s) = avg_C / F_v * 1e-3   (Mcycles/GHz = 1e-3 s)
    #    avg comm time (s) = avg_D / rate_ref
    avg_C = np.mean([s.C for s in subtasks])
    avg_D = np.mean([s.D_in for s in subtasks])
    t_cmp_ref = avg_C / cfg.F_vehicle_GHz * 1e-3          # seconds
    rate_ref_mbps = 5.0
    t_comm_ref = avg_D / rate_ref_mbps                     # seconds
    current_ccr = (t_comm_ref / max(t_cmp_ref, 1e-9)) if t_cmp_ref > 0 else 1.0
    if current_ccr > 0:
        scale = cfg.dag_ccr / current_ccr
        # Clamp scale to a reasonable range to avoid extreme D values
        scale = float(np.clip(scale, 0.2, 5.0))
        for s in subtasks:
            s.D_in *= scale
            s.D_out *= scale

    # 4) DAG deadline: set from the TRUE all-local critical-path makespan.
    #    Local service time per subtask = C_Mc / F_v_GHz * 1e-3 s. The critical
    #    path is the longest weighted path through the DAG; its length is the
    #    fastest the DAG can possibly finish if executed entirely on-vehicle.
    #    We then set T_max = deadline_factor * cp_local, floored at T_max_s.
    #    (Previously this used a heuristic with a 1e3 unit error that inflated
    #     deadlines ~25x, making the reliability/deadline objective meaningless.)
    local_t = [st.C / cfg.F_vehicle_GHz * 1e-3 for st in subtasks]
    longest = np.zeros(N)
    order4 = list(range(N))
    # Topological order of the generated DAG (parents precede children by
    # construction, so simple forward pass in index order is valid here).
    for i in range(N):
        if subtasks[i].parents:
            longest[i] = max(longest[p] for p in subtasks[i].parents) + local_t[i]
        else:
            longest[i] = local_t[i]
    cp_local = float(longest.max())
    T_max = max(cfg.T_max_s, cfg.deadline_factor * cp_local)

    return DAG(vid=vid, dag_id=dag_id, subtasks=subtasks,
               T_max=T_max, edges=edges)


def generate_dags_for_fleet(cfg: SimConfig,
                            V: int,
                            rng: np.random.Generator) -> List[DAG]:
    """One DAG per vehicle per slot (vid 0..V-1)."""
    return [generate_dag(cfg, vid=v, dag_id=0, rng=rng)
            for v in range(V)]
