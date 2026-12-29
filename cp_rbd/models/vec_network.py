import numpy as np
from ..config import RBDSimulationConfig
from .dag_application import DAGApplication


class VECNetwork:
    """Vehicular Edge Computing network model.

    Generates the simulation scenario: vehicles with positions and speeds,
    RSU/MEC server placement, DAG-based application generation per vehicle.
    """

    def __init__(self, config: RBDSimulationConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng

        V = config.num_vehicles
        R = config.num_mec_servers

        # Vehicle positions and mobility
        self.vehicle_positions = np.column_stack([
            rng.uniform(0, config.area_size[0], V),
            rng.uniform(0, config.area_size[1], V),
        ])
        self.vehicle_speeds = rng.uniform(*config.vehicle_speed_range, V)

        # RSU positions
        self.rsu_positions = np.array(config.rsu_positions, dtype=float)

        # MEC server CPU capacities (slight heterogeneity)
        self.F_edge_max = config.F_edge * 1e9 * rng.uniform(0.9, 1.1, R)  # Hz
        self.F_edge_per_core = config.F_edge * 1e9  # per-core Hz

        # Bandwidth pool per server
        self.B_edge = config.B_vehicle_edge  # Hz per server

        # Distance matrix: vehicle x RSU
        self.dist_matrix = np.zeros((V, R))
        for v in range(V):
            for r in range(R):
                dx = self.vehicle_positions[v, 0] - self.rsu_positions[r, 0]
                dy = self.vehicle_positions[v, 1] - self.rsu_positions[r, 1]
                self.dist_matrix[v, r] = np.hypot(dx, dy)

        # Vehicle-RSU availability
        self.available = (self.dist_matrix <= config.rsu_coverage).astype(float)

        # Generate DAG applications per vehicle
        self.applications: dict = {}  # {vehicle_id: [DAGApplication, ...]}
        self.app_map: list = []       # [(v, app_idx, subtask_idx), ...] flat list
        for v in range(V):
            num_apps = int(rng.integers(config.num_apps_per_vehicle[0],
                                        config.num_apps_per_vehicle[1] + 1))
            apps = []
            for _ in range(num_apps):
                n = int(rng.integers(config.subtasks_per_app[0],
                                     config.subtasks_per_app[1] + 1))
                dag = DAGApplication(
                    num_subtasks=n, rng=rng,
                    workload_range=config.subtask_workload_range,
                    data_range=config.subtask_data_range,
                    density=config.dag_density,
                )
                apps.append(dag)
                for s in range(n):
                    self.app_map.append((v, len(apps) - 1, s))
            self.applications[v] = apps

        self.total_subtasks = len(self.app_map)

        # O(1) lookup: (v, a, s) -> flat index
        self._subtask_index: dict = {}
        for i, (ve, ap, st) in enumerate(self.app_map):
            self._subtask_index[(ve, ap, st)] = i

    def get_subtask_idx(self, v: int, a: int, s: int) -> int:
        """Get flat index for (vehicle, app, subtask) in O(1)."""
        try:
            return self._subtask_index[(v, a, s)]
        except KeyError:
            raise KeyError(f"Subtask ({v},{a},{s}) not found")

    def compute_channel_rate(self, v: int, r: int, P_tx: float, B: float,
                              sol=None) -> float:
        """Shannon capacity with inter-vehicle interference: B * log2(1 + SINR).

        Eq (4): R = B * log2(1 + P*h / (I + N0))
        where I = sum_{v' != v} P_{v'} * h_{v'} is aggregate uplink interference.
        """
        dist = self.dist_matrix[v, r]
        if dist < 1.0:
            dist = 1.0
        pl = self.config.path_loss_const / (dist ** self.config.path_loss_exp)

        # Inter-vehicle interference I_v,s (Eq 4)
        interference = 0.0
        if sol is not None:
            for v2 in range(self.config.num_vehicles):
                if v2 != v:
                    P2 = sol.P_tx[v2, r] if isinstance(sol.P_tx, np.ndarray) else 0.0
                    if P2 > 0:
                        d2 = self.dist_matrix[v2, r]
                        pl2 = self.config.path_loss_const / (max(d2, 1.0) ** self.config.path_loss_exp)
                        interference += P2 * pl2

        sinr = (P_tx * pl) / (interference + self.config.sigma2)
        return float(B * np.log2(1.0 + sinr))

    def at(self, flat_idx: int) -> tuple:
        return self.app_map[flat_idx]
