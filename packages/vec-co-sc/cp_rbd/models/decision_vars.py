import numpy as np
from ..config import RBDSimulationConfig


class CPRBDSolution:
    """Decision variable encoding for CP-RBD.

    For each (vehicle, app, subtask):
      - offload_target: -1 = local, 0..R-1 = MEC server, R = cloud

    For each vehicle:
      - P_tx[vehicle, server]: transmission power
      - B_alloc[vehicle, server]: bandwidth allocation
    """

    def __init__(self, config: RBDSimulationConfig, total_subtasks: int):
        self.config = config
        self.N = total_subtasks
        self.R = config.num_mec_servers

        # offload_target[i] in {-1, 0, 1, ..., R-1, R}
        self.offload_target = np.full(self.N, -2, dtype=int)

        # CPU frequency allocated to each subtask (GHz)
        self.cpu_freq = np.zeros(self.N, dtype=float)

        # Transmission power: shape (V, R)
        self.P_tx = np.zeros((config.num_vehicles, self.R), dtype=float)

        # Bandwidth allocation: shape (V, R)
        self.B_alloc = np.zeros((config.num_vehicles, self.R), dtype=float)

        self.objectives = np.zeros(4, dtype=float)
        self.constraint_violations = 0.0
        self.feasible = False

    def clone(self) -> 'CPRBDSolution':
        c = CPRBDSolution(self.config, self.N)
        c.offload_target = self.offload_target.copy()
        c.cpu_freq = self.cpu_freq.copy()
        c.P_tx = self.P_tx.copy()
        c.B_alloc = self.B_alloc.copy()
        c.objectives = self.objectives.copy()
        c.constraint_violations = self.constraint_violations
        c.feasible = self.feasible
        return c

    def random_initialize(self, network, rng: np.random.Generator):
        V = self.config.num_vehicles
        R = self.R
        for i, (v, a, s) in enumerate(network.app_map):
            # Offloading decision: biased toward edge if available
            avail_servers = [r for r in range(R) if network.available[v, r] > 0]
            choices = [-1] + avail_servers + [R]
            weights = np.ones(len(choices))
            if len(avail_servers) > 0:
                weights[0] = 0.2      # less local probability
                for j in range(1, len(avail_servers) + 1):
                    weights[j] = 0.6 / len(avail_servers)  # more edge prob
                weights[-1] = 0.2     # cloud
            self.offload_target[i] = int(rng.choice(choices, p=weights / weights.sum()))

            # CPU frequency
            if self.offload_target[i] == -1:
                self.cpu_freq[i] = rng.uniform(0.5, 1.0) * self.config.F_local
            elif self.offload_target[i] == R:
                self.cpu_freq[i] = self.config.F_cloud * 0.5
            else:
                self.cpu_freq[i] = rng.uniform(0.5, 1.0) * self.config.F_edge

        # Transmission power & bandwidth
        for v in range(V):
            for r in range(R):
                self.P_tx[v, r] = rng.uniform(0.1, self.config.P_max)
                self.B_alloc[v, r] = rng.uniform(1e6, self.config.B_vehicle_edge / V)

    def decode_offloading(self, i: int) -> tuple:
        """Returns ('local', None) or ('edge', server_idx) or ('cloud', None)."""
        t = self.offload_target[i]
        if t == -1:
            return ('local', None)
        elif t == self.R:
            return ('cloud', None)
        else:
            return ('edge', int(t))
