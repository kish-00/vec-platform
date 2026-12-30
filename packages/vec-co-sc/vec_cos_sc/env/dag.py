"""DAG-based subtask model: G_v,k = (N_v,k, L_v,k)."""
from __future__ import annotations
import numpy as np
from collections import defaultdict


class TaskDAG:
    """A vehicular application's task graph."""

    def __init__(self, num_subtasks: int, vehicle_id: int, task_id: int,
                 service_type: int, rng: np.random.Generator,
                 data_range: tuple = (50e3, 300e3),
                 cpb_range: tuple = (10e6, 200e6)):
        self.vehicle_id = vehicle_id
        self.task_id = task_id
        self.service_type = service_type
        self.num_subtasks = num_subtasks
        self.subtask_data = rng.uniform(*data_range, num_subtasks)            # bits
        self.subtask_cpu_cycles_per_bit = rng.uniform(*cpb_range, num_subtasks)  # cycles/bit
        self.subtask_cpu_cycles = self.subtask_cpu_cycles_per_bit * self.subtask_data  # total cycles
        self.precedence = self._generate_precedence(rng)

    def _generate_precedence(self, rng: np.random.Generator) -> list:
        """Random DAG: every later node depends on 1-2 earlier nodes."""
        links = []
        for j in range(1, self.num_subtasks):
            n_parents = int(rng.integers(1, min(j + 1, 3)))
            parents = rng.choice(j, size=min(n_parents, j), replace=False)
            for p in parents:
                links.append((int(p), j))
        return links

    def topological_order(self) -> list:
        """Kahn's algorithm for topological ordering."""
        in_degree: dict = defaultdict(int)
        adj: dict = defaultdict(list)
        for u, v in self.precedence:
            adj[u].append(v)
            in_degree[v] += 1
        queue = [i for i in range(self.num_subtasks) if in_degree[i] == 0]
        order: list = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for nb in adj[node]:
                in_degree[nb] -= 1
                if in_degree[nb] == 0:
                    queue.append(nb)
        return order
