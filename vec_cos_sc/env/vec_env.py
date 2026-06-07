"""VEC environment: vehicles, tasks, servers, service caching topology."""
from __future__ import annotations
import numpy as np
from .dag import TaskDAG


class VECEnvironment:
    """Generates the VEC scenario: vehicles, RSU positions, task DAGs, services."""

    def __init__(self, config, rng: np.random.Generator | None = None):
        self.config = config
        self.rng = rng if rng is not None else np.random.default_rng(config.seed)

        V = config.num_vehicles
        R = config.num_mec_servers
        K = config.num_services

        # Vehicle positions and speeds
        self.vehicle_positions = np.column_stack([
            self.rng.uniform(0, config.area_size[0], V),
            self.rng.uniform(0, config.area_size[1], V),
        ])
        self.vehicle_speeds = self.rng.uniform(*config.vehicle_speed_range, V)
        self.vehicle_directions = self.rng.uniform(0, 2 * np.pi, V)

        # Per-server CPU capacities (with small heterogeneity)
        self.F_edge_max = config.F_edge * 1e9 * self.rng.uniform(0.9, 1.1, R)

        # Per-server bandwidth pool
        self.B_max_per_server = np.full(R, config.B_vehicle_edge)

        # Vehicle-RSU association (which RSU each vehicle can reach)
        self.availability: dict = {}
        for v in range(V):
            for r in range(R):
                rsu_x, rsu_y = config.rsu_positions[r]
                vx, vy = self.vehicle_positions[v]
                dist = np.hypot(vx - rsu_x, vy - rsu_y)
                self.availability[(v, r, 0)] = 1 if dist <= config.rsu_coverage else 0

        # Tasks: each vehicle has a few DAGs of different service types
        self.vehicle_tasks: dict = {}
        for v in range(V):
            num_tasks = int(self.rng.integers(1, 4))
            for k in range(num_tasks):
                num_subtasks = int(self.rng.integers(3, 7))
                service_type = int(self.rng.integers(0, K))
                dag = TaskDAG(
                    num_subtasks=num_subtasks,
                    vehicle_id=v,
                    task_id=k,
                    service_type=service_type,
                    rng=self.rng,
                    data_range=config.task_data_range,
                    cpb_range=config.cpu_cycles_per_bit_range,
                )
                self.vehicle_tasks[(v, k)] = dag

        self.total_subtasks = sum(d.num_subtasks for d in self.vehicle_tasks.values())
        self.total_tasks = sum(1 for _ in self.vehicle_tasks)

        print(f"[ENV] V={V} vehicles, R={R} MEC servers, K={K} services")
        print(f"[ENV] {self.total_tasks} task DAGs, {self.total_subtasks} subtasks total")

    # ---------------------------------------------------------------- helpers
    def update_vehicle_positions(self, dt: float = 1.0) -> None:
        """Move vehicles by their velocity vectors and bounce off area bounds."""
        dx = self.vehicle_speeds * np.cos(self.vehicle_directions) * dt
        dy = self.vehicle_speeds * np.sin(self.vehicle_directions) * dt
        new = self.vehicle_positions + np.column_stack([dx, dy])
        # Bounce off boundaries
        for axis, size in enumerate(self.config.area_size):
            out_low = new[:, axis] < 0
            out_high = new[:, axis] > size
            self.vehicle_directions[out_low | out_high] = \
                (2 * np.pi - self.vehicle_directions[out_low | out_high]) % (2 * np.pi)
            new[:, axis] = np.clip(new[:, axis], 0, size)
        self.vehicle_positions = new
        # Refresh availability
        for v in range(self.config.num_vehicles):
            for r in range(self.config.num_mec_servers):
                rsu_x, rsu_y = self.config.rsu_positions[r]
                vx, vy = self.vehicle_positions[v]
                dist = np.hypot(vx - rsu_x, vy - rsu_y)
                self.availability[(v, r, 0)] = 1 if dist <= self.config.rsu_coverage else 0
