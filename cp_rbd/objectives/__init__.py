import numpy as np


class ObjectiveCalculator:
    """Computes 4 objectives for CP-RBD solutions.

    J_E = Energy consumption (local + transmission + MEC)
    J_D = DAG completion delay (makespan)
    J_B = Load imbalance across MEC servers
    J_R = Reliability risk (deadline violation probability)
    """

    def __init__(self, network):
        self.net = network
        self.cfg = network.config
        self.V = self.cfg.num_vehicles
        self.R = self.cfg.num_mec_servers

        # Pre-compute deadlines per application
        self.deadlines = {}
        for v, apps in network.applications.items():
            for a, dag in enumerate(apps):
                min_time = self._estimate_min_time(dag)
                self.deadlines[(v, a)] = self.cfg.deadline_factor * min_time

    def _estimate_min_time(self, dag) -> float:
        fast_time = max(dag.workload) / self.cfg.F_local
        return fast_time * dag.num_subtasks * 0.5

    def evaluate(self, sol) -> np.ndarray:
        J_E = self._compute_energy(sol)
        J_D = self._compute_delay(sol)
        J_B = self._compute_load_balance(sol)
        J_R = self._compute_reliability(sol)
        sol.objectives = np.array([J_E, J_D, J_B, J_R], dtype=float)
        sol.constraint_violations = self._compute_constraints(sol)
        sol.feasible = sol.constraint_violations < 1e-6
        return sol.objectives

    def _subtask_time(self, v, a, s, sol) -> float:
        """Compute execution time of one subtask."""
        cfg = self.cfg
        dag = self.net.applications[v][a]
        idx = self.net.get_subtask_idx(v, a, s)
        t = sol.offload_target[idx]
        C = dag.workload[s] * 1e9       # cycles
        D = dag.data_size[s] * 1e6      # bytes -> bits (MB * 8e6)

        if t == -1:                     # local execution
            f = max(sol.cpu_freq[idx], 0.1) * 1e9
            return C / f

        elif t == cfg.num_mec_servers:  # cloud
            return C / (cfg.F_cloud * 1e9)

        else:                           # edge server r
            r = t
            P = max(sol.P_tx[v, r], 0.01)
            B = max(sol.B_alloc[v, r], 1e6)
            rate = self.net.compute_channel_rate(v, r, P, B)
            tx_time = D / max(rate, 1e3)
            f = max(sol.cpu_freq[idx], 0.1) * 1e9
            comp_time = C / f
            return tx_time + comp_time

    def _subtask_tx_time(self, v, a, s, sol) -> float:
        """Transmission time only (for energy calculation)."""
        cfg = self.cfg
        dag = self.net.applications[v][a]
        idx = self.net.get_subtask_idx(v, a, s)
        t = sol.offload_target[idx]
        if t == -1 or t == cfg.num_mec_servers:
            return 0.0
        r = t
        P = max(sol.P_tx[v, r], 0.01)
        B = max(sol.B_alloc[v, r], 1e6)
        rate = self.net.compute_channel_rate(v, r, P, B)
        D = dag.data_size[s] * 1e6
        return D / max(rate, 1e3)

    def _compute_energy(self, sol) -> float:
        """J_E: sum of local computing + transmission + MEC computing energy."""
        cfg = self.cfg
        total = 0.0

        for v, apps in self.net.applications.items():
            for a, dag in enumerate(apps):
                for s in range(dag.num_subtasks):
                    idx = self.net.get_subtask_idx(v, a, s)
                    t = sol.offload_target[idx]
                    C = dag.workload[s] * 1e9
                    kappa = 1e-28

                    if t == -1:         # local
                        f = max(sol.cpu_freq[idx], 0.1) * 1e9
                        total += kappa * C * f * f

                    elif t == cfg.num_mec_servers:  # cloud (tx only)
                        total += cfg.P_max * self._subtask_tx_time(v, a, s, sol)

                    else:               # edge: tx + computing
                        r = t
                        P = max(sol.P_tx[v, r], 0.01)
                        tx_t = self._subtask_tx_time(v, a, s, sol)
                        f = max(sol.cpu_freq[idx], 0.1) * 1e9
                        comp_t = C / f
                        total += P * tx_t
                        total += kappa * C * f * f
        return total

    def _compute_delay(self, sol) -> float:
        """J_D: DAG makespan summed across all applications."""
        total_delay = 0.0

        for v, apps in self.net.applications.items():
            for a, dag in enumerate(apps):
                N = dag.num_subtasks
                sub_times = np.array([
                    self._subtask_time(v, a, s, sol) for s in range(N)
                ])

                EFT = np.zeros(N)
                for j in range(N):
                    preds = dag.get_predecessors(j)
                    if not preds:
                        EFT[j] = sub_times[j]
                    else:
                        EFT[j] = max(EFT[p] for p in preds) + sub_times[j]

                makespan = max(EFT)
                total_delay += makespan

        return total_delay

    def _compute_load_balance(self, sol) -> float:
        """J_B: variance of CPU utilization across MEC servers."""
        R = self.R
        total_capacity = self.net.F_edge_max.sum()
        if total_capacity == 0:
            return 1.0

        server_load = np.zeros(R)
        for v, apps in self.net.applications.items():
            for a, dag in enumerate(apps):
                for s in range(dag.num_subtasks):
                    idx = self.net.get_subtask_idx(v, a, s)
                    t = sol.offload_target[idx]
                    if 0 <= t < R:
                        server_load[t] += sol.cpu_freq[idx] * 1e9

        utilization = np.zeros(R)
        for r in range(R):
            utilization[r] = server_load[r] / max(self.net.F_edge_max[r], 1e6)

        return float(np.var(utilization))

    def _compute_reliability(self, sol) -> float:
        """J_R: deadline violation risk."""
        total_risk = 0.0

        for v, apps in self.net.applications.items():
            for a, dag in enumerate(apps):
                N = dag.num_subtasks
                sub_times = np.array([
                    self._subtask_time(v, a, s, sol) for s in range(N)
                ])

                EFT = np.zeros(N)
                for j in range(N):
                    preds = dag.get_predecessors(j)
                    if not preds:
                        EFT[j] = sub_times[j]
                    else:
                        EFT[j] = max(EFT[p] for p in preds) + sub_times[j]

                makespan = max(EFT)
                deadline = self.deadlines[(v, a)]

                if makespan > deadline:
                    total_risk += (makespan - deadline) / max(deadline, 1.0)

        return total_risk

    def _compute_constraints(self, sol) -> float:
        """Total constraint violation (deadline, power, bandwidth)."""
        cfg = self.cfg
        violations = 0.0

        for v in range(self.V):
            for r in range(self.R):
                if sol.P_tx[v, r] > cfg.P_max + 1e-6:
                    violations += (sol.P_tx[v, r] - cfg.P_max) / cfg.P_max
                max_b = cfg.B_vehicle_edge / max(self.V, 1)
                if sol.B_alloc[v, r] > max_b + 1e-6:
                    violations += (sol.B_alloc[v, r] - max_b) / max_b

        for idx in range(sol.N):
            if sol.cpu_freq[idx] <= 0:
                violations += 0.1

        return violations

    def compute_per_app_makespan(self, sol) -> dict:
        makespans = {}
        for v, apps in self.net.applications.items():
            for a, dag in enumerate(apps):
                N = dag.num_subtasks
                sub_times = np.array([
                    self._subtask_time(v, a, s, sol) for s in range(N)
                ])
                EFT = np.zeros(N)
                for j in range(N):
                    preds = dag.get_predecessors(j)
                    if not preds:
                        EFT[j] = sub_times[j]
                    else:
                        EFT[j] = max(EFT[p] for p in preds) + sub_times[j]
                makespans[(v, a)] = max(EFT)
        return makespans
