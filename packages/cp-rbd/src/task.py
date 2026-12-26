"""
task.py
=======
Data structures for subtasks, applications (DAGs), vehicles and MEC servers.

Design goals:
    * Plain Python dataclasses - no implicit state, easy to pickle/serialize.
    * DAG precedence stored as adjacency list of indices for fast traversal.
    * Every entity carries enough context for the optimizer to act on it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Network entities
# ---------------------------------------------------------------------------
@dataclass
class Vehicle:
    vid: int
    pos: np.ndarray                 # shape (2,) - [x, y] in meters
    speed: float                    # m/s
    heading: float                  # radians
    F_v: float                      # onboard CPU capacity, GHz
    P_max: float                    # max transmit power, mW

    def move(self, dt: float, bounds: Tuple[float, float]) -> None:
        """Update position using Manhattan mobility (snap to roads)."""
        self.pos = self.pos + self.speed * dt * np.array([np.cos(self.heading),
                                                           np.sin(self.heading)])
        # Bounce off boundaries
        if self.pos[0] < 0 or self.pos[0] > bounds[0]:
            self.pos[0] = np.clip(self.pos[0], 0, bounds[0])
            self.heading = np.pi - self.heading
        if self.pos[1] < 0 or self.pos[1] > bounds[1]:
            self.pos[1] = np.clip(self.pos[1], 0, bounds[1])
            self.heading = -self.heading


@dataclass
class MECServer:
    sid: int
    pos: np.ndarray                 # shape (2,)
    F_max: float                    # total CPU capacity, GHz
    B_max: float                    # total bandwidth, MHz


# ---------------------------------------------------------------------------
# Application / DAG
# ---------------------------------------------------------------------------
@dataclass
class Subtask:
    sid: int
    C: float                        # CPU cycles, Mcycles
    D_in: float                     # input data, Mbits
    D_out: float                    # output data, Mbits
    parents: List[int] = field(default_factory=list)
    children: List[int] = field(default_factory=list)


@dataclass
class DAG:
    vid: int                        # owning vehicle
    dag_id: int
    subtasks: List[Subtask]
    T_max: float                    # deadline (s)
    # adjacency list of edges (i -> j)
    edges: List[Tuple[int, int]] = field(default_factory=list)
    # Memoized topology caches (populated lazily, reused across thousands of
    # makespan / reliability evaluations).  A DAG is immutable after creation,
    # so these are safe to compute once.
    _topo: Optional[List[int]] = field(default=None, repr=False, compare=False)
    _parents_arr: Optional[List[List[int]]] = field(default=None, repr=False,
                                                    compare=False)

    @property
    def N(self) -> int:
        return len(self.subtasks)

    def topological_order(self) -> List[int]:
        """Kahn's algorithm - O(V+E). Result is memoized."""
        if self._topo is not None:
            return self._topo
        indeg = [0] * self.N
        for _, j in self.edges:
            indeg[j] += 1
        from collections import deque
        q = deque([i for i in range(self.N) if indeg[i] == 0])
        order = []
        while q:
            i = q.popleft()
            order.append(i)
            for j in self.subtasks[i].children:
                indeg[j] -= 1
                if indeg[j] == 0:
                    q.append(j)
        if len(order) != self.N:
            raise ValueError("DAG has a cycle - topological sort failed.")
        self._topo = order
        return order

    def parents_of(self, i: int) -> List[int]:
        """Memoized parent index list for node i (avoids attribute lookups
        and repeated list builds in the hot makespan loop)."""
        if self._parents_arr is None:
            self._parents_arr = [list(s.parents) for s in self.subtasks]
        return self._parents_arr[i]

    def entry_nodes(self) -> List[int]:
        return [i for i, s in enumerate(self.subtasks) if not s.parents]

    def exit_nodes(self) -> List[int]:
        return [i for i, s in enumerate(self.subtasks) if not s.children]


# ---------------------------------------------------------------------------
# Solution containers
# ---------------------------------------------------------------------------
@dataclass
class Solution:
    """One feasible assignment + resource allocation for a single DAG."""
    dag: DAG
    # placement: x[i] in {0, 1, ..., R}  (0 = local)
    x: np.ndarray                   # shape (N,), int
    # continuous resources
    f: np.ndarray                   # shape (N,), GHz allocated
    P: np.ndarray                   # shape (N,), mW transmit power
    B: np.ndarray                   # shape (N,), MHz bandwidth
    # computed metrics
    service_times: np.ndarray       # shape (N,), per-subtask service time (s)
    start_times: np.ndarray         # shape (N,)
    finish_times: np.ndarray        # shape (N,)
    makespan_mean: float = 0.0
    makespan_var: float = 0.0
    energy: float = 0.0
    deadline_violation: float = 0.0          # Eq. (21): Pr(T_DAG > T_max), pure MC probability
    safety_slack: float = 0.0                # Eq. (29): normalized (mu + beta*sigma - T_max)/T_max, optimizer penalty

    def objective_tuple(self) -> Tuple[float, float, float, float]:
        """Return (energy, delay, load_imbalance_contrib, reliability_risk).

        Load imbalance is computed at the fleet level (in ResourceManager),
        so this returns only the per-DAG CPU demand footprint for the
        aggregator to use.
        """
        return (self.energy, self.makespan_mean,
                float(self.x[self.x > 0].size),  # offload count (proxy)
                self.deadline_violation)
