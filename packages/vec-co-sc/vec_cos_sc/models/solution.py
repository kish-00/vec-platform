"""Solution representation: a CO-SC decision (offloading + caching + resources)."""
from __future__ import annotations
import numpy as np


class Solution:
    """Represents a CO-SC decision with offloading, caching, and resource allocation."""

    def __init__(self, env):
        self.env = env
        self.x: dict = {}
        self.y: dict = {}
        self.f_alloc: dict = {}
        self.P_tx: dict = {}
        self.B_alloc: dict = {}
        self.objectives = None
        self.constraint_violations = 0
        self.rank = np.inf
        self.crowding_distance = 0.0

    def random_initialize(self, rng: np.random.Generator) -> None:
        """Random initialization of decision variables."""
        env = self.env
        cfg = env.config
        R = cfg.num_mec_servers

        self.x = {}
        for (v, k), dag in env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s_choices = [0]  # local always
                for s in range(R):
                    if env.availability.get((v, s, 0), 0) == 1:
                        s_choices.append(s + 1)
                s_choices.append(R + 1)  # cloud always
                self.x[(v, k, i)] = int(rng.choice(s_choices))

        self.y = {}
        for s in range(R):
            cached = rng.choice(cfg.num_services,
                                size=cfg.max_storage_per_server,
                                replace=False)
            for k in range(cfg.num_services):
                self.y[(s, k)] = 1 if k in cached else 0

        self.f_alloc = {}
        for (v, k), dag in env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = self.x[(v, k, i)]
                if 1 <= s <= R:
                    self.f_alloc[(v, k, i)] = rng.uniform(0.01, 0.1) * cfg.F_edge * 1e9
                elif s == 0:
                    self.f_alloc[(v, k, i)] = cfg.F_local * 1e9
                else:
                    self.f_alloc[(v, k, i)] = cfg.F_cloud * 1e9

        self.P_tx = {}
        for v in range(cfg.num_vehicles):
            for s in range(R):
                self.P_tx[(v, s)] = rng.uniform(0.1, cfg.P_max)

        self.B_alloc = {}
        for v in range(cfg.num_vehicles):
            for s in range(R):
                self.B_alloc[(v, s)] = rng.uniform(1e6, cfg.B_vehicle_edge / cfg.num_vehicles)

    def clone(self):
        """Deep copy this solution."""
        c = Solution(self.env)
        c.x = dict(self.x)
        c.y = dict(self.y)
        c.f_alloc = dict(self.f_alloc)
        c.P_tx = dict(self.P_tx)
        c.B_alloc = dict(self.B_alloc)
        c.objectives = np.copy(self.objectives) if self.objectives is not None else None
        c.constraint_violations = self.constraint_violations
        c.rank = self.rank
        c.crowding_distance = self.crowding_distance
        return c
