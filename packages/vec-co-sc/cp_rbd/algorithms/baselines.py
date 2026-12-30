import numpy as np
from ..config import RBDSimulationConfig
from ..models import VECNetwork, CPRBDSolution
from ..objectives import ObjectiveCalculator
from .cp_rbd import CPRBD


class LocalOnly:
    """Baseline 1: All subtasks execute on the local vehicle CPU.

    No transmission energy, but high delay for complex DAGs.
    """
    def __init__(self, config: RBDSimulationConfig, network: VECNetwork,
                 obj_calc: ObjectiveCalculator):
        self.cfg = config
        self.net = network
        self.obj = obj_calc
        self.N = network.total_subtasks

    def run(self, rng: np.random.Generator) -> CPRBDSolution:
        sol = CPRBDSolution(self.cfg, self.N)
        for i, (v, a, s) in enumerate(self.net.app_map):
            sol.offload_target[i] = -1
            sol.cpu_freq[i] = self.cfg.F_local
        self.obj.evaluate(sol)
        return sol


class FullEdgeOffload:
    """Baseline 2: All subtasks offloaded to the nearest available RSU.

    Low delay, high transmission energy. Falls back to cloud if no RSU available.
    """
    def __init__(self, config: RBDSimulationConfig, network: VECNetwork,
                 obj_calc: ObjectiveCalculator):
        self.cfg = config
        self.net = network
        self.obj = obj_calc
        self.N = network.total_subtasks

    def run(self, rng: np.random.Generator) -> CPRBDSolution:
        sol = CPRBDSolution(self.cfg, self.N)
        for i, (v, a, s) in enumerate(self.net.app_map):
            avail = [r for r in range(self.cfg.num_mec_servers)
                     if self.net.available[v, r] > 0]
            if avail:
                nearest = min(avail, key=lambda r: self.net.dist_matrix[v, r])
                sol.offload_target[i] = nearest
                sol.cpu_freq[i] = self.cfg.F_edge
            else:
                sol.offload_target[i] = self.cfg.num_mec_servers
                sol.cpu_freq[i] = self.cfg.F_cloud

        for v in range(self.cfg.num_vehicles):
            for r in range(self.cfg.num_mec_servers):
                sol.P_tx[v, r] = self.cfg.P_max
                sol.B_alloc[v, r] = self.cfg.B_vehicle_edge / self.cfg.num_vehicles

        self.obj.evaluate(sol)
        return sol


class RandomOffload:
    """Baseline 3: Each subtask offloaded to a randomly chosen target.

    Serves as stochastic lower bound for comparison.
    """
    def __init__(self, config: RBDSimulationConfig, network: VECNetwork,
                 obj_calc: ObjectiveCalculator):
        self.cfg = config
        self.net = network
        self.obj = obj_calc
        self.N = network.total_subtasks

    def run(self, rng: np.random.Generator) -> CPRBDSolution:
        sol = CPRBDSolution(self.cfg, self.N)
        sol.random_initialize(self.net, rng)
        self.obj.evaluate(sol)
        return sol


class GreedyNearestRSU:
    """Baseline 4: Greedy nearest-RSU offloading with minimum CPU allocation.

    Offload to the nearest accessible RSU. Allocate just enough CPU to meet deadlines.
    Standard baseline from VEC literature (Liu et al. 2023, Zhang et al. 2024).
    """
    def __init__(self, config: RBDSimulationConfig, network: VECNetwork,
                 obj_calc: ObjectiveCalculator):
        self.cfg = config
        self.net = network
        self.obj = obj_calc
        self.N = network.total_subtasks

    def run(self, rng: np.random.Generator) -> CPRBDSolution:
        sol = CPRBDSolution(self.cfg, self.N)
        R = self.cfg.num_mec_servers

        for i, (v, a, s) in enumerate(self.net.app_map):
            avail = [r for r in range(R) if self.net.available[v, r] > 0]

            if avail:
                nearest = min(avail, key=lambda r: self.net.dist_matrix[v, r])
                sol.offload_target[i] = nearest
                sol.cpu_freq[i] = self.cfg.F_edge * 0.5
            else:
                sol.offload_target[i] = self.cfg.num_mec_servers
                sol.cpu_freq[i] = self.cfg.F_cloud * 0.5

        for v in range(self.cfg.num_vehicles):
            for r in range(R):
                sol.P_tx[v, r] = self.cfg.P_max * 0.8
                sol.B_alloc[v, r] = self.cfg.B_vehicle_edge / self.cfg.num_vehicles

        self.obj.evaluate(sol)
        return sol
