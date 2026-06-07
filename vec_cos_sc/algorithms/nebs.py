from __future__ import annotations
import numpy as np
from .base import AlgorithmBase
from ..models import Solution


class NEBS(AlgorithmBase):
    """Nearest-Edge Baseline: every subtask is sent to the closest available RSU.

    Service caching is uniform-random; resource allocation is uniform.
    """

    name = "NEBS"

    def run(self, verbose: bool = True):
        if verbose:
            print("  [NEBS] Nearest-Edge Baseline")
        cfg = self.env.config
        R = cfg.num_mec_servers
        sol = Solution(self.env)

        for (v, k), dag in self.env.vehicle_tasks.items():
            nearest = None
            nearest_dist = float("inf")
            for s in range(R):
                if self.env.availability.get((v, s, 0), 0) == 1:
                    rsu_x, rsu_y = cfg.rsu_positions[s]
                    vx, vy = self.env.vehicle_positions[v]
                    d = np.hypot(vx - rsu_x, vy - rsu_y)
                    if d < nearest_dist:
                        nearest_dist = d
                        nearest = s
            chosen = (nearest + 1) if nearest is not None else 0
            for i in range(dag.num_subtasks):
                sol.x[(v, k, i)] = chosen

        for s in range(R):
            cached = np.random.choice(cfg.num_services, size=cfg.max_storage_per_server, replace=False)
            for k in range(cfg.num_services):
                sol.y[(s, k)] = 1 if k in cached else 0

        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                if 1 <= sol.x[(v, k, i)] <= R:
                    sol.f_alloc[(v, k, i)] = cfg.F_edge * 1e9 * 0.1
        for v in range(cfg.num_vehicles):
            for s in range(R):
                if self.env.availability.get((v, s, 0), 0) == 1:
                    sol.P_tx[(v, s)] = 0.5
                    sol.B_alloc[(v, s)] = cfg.B_vehicle_edge / cfg.num_vehicles

        self.evaluator.evaluate(sol)
        return [sol], [float(np.sum(sol.objectives))]
