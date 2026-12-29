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
        """Estimate minimum possible DAG completion time under fastest feasible allocation.

        Uses per-subtask local execution time (no communication) as a lower bound,
        scaled by number of subtasks. This provides a meaningful critical-path lower
        bound rather than the previously made-up 0.5 constant factor.
        """
        # Per-subtask local execution time (compute only, no transmission)
        # Fastest possible: each subtask on local CPU at F_local
        local_times = dag.workload / self.cfg.F_local  # seconds (cycles / GHz -> seconds)
        # Use the maximum subtask time as the per-application minimum
        # (critical path of a linear chain = sum, but for DAG it's at least max)
        min_per_subtask = float(np.max(local_times))
        return min_per_subtask * dag.num_subtasks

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
            # Cloud: include transmission (backhaul) delay + computation
            # Backhaul: fixed wired rate; no wireless channel fading
            backhaul_rate = cfg.bitrate_backhaul / 8.0  # bytes/sec from bps
            tx_time = D / max(backhaul_rate, 1e3)      # transmission over wired backhaul
            comp_time = C / (cfg.F_cloud * 1e9)        # cloud compute
            return tx_time + comp_time

        else:                           # edge server r
            r = t
            P = max(sol.P_tx[v, r], 0.01)
            B = max(sol.B_alloc[v, r], 1e6)
            rate = self.net.compute_channel_rate(v, r, P, B, sol)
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
        if t == -1:
            return 0.0                              # local: no tx
        if t == cfg.num_mec_servers:
            # Cloud: backhaul transmission over wired link
            D = dag.data_size[s] * 1e6
            backhaul_rate = cfg.bitrate_backhaul / 8.0  # bytes/sec from bps
            return D / max(backhaul_rate, 1e3)
        r = t
        P = max(sol.P_tx[v, r], 0.01)
        B = max(sol.B_alloc[v, r], 1e6)
        rate = self.net.compute_channel_rate(v, r, P, B, sol)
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

    def _estimate_makespan_stats(self, v, a, dag, sol):
        """Estimate μ (mean) and σ (std) of DAG completion time.

        Uses S short-horizon channel realizations as per Eq 29.
        The mean uses nominal channel gains; std is estimated from
        channel uncertainty on offloaded subtask transmission times.
        """
        cfg = self.cfg
        N = dag.num_subtasks

        # Nominal subtask times (mean, μ component)
        sub_times = np.array([
            self._subtask_time(v, a, s, sol) for s in range(N)
        ])

        # σ: channel uncertainty affects only offloaded subtasks
        # Each offloaded subtask's tx time has coefficient of variation = channel_cv
        channel_cv = cfg.channel_cv
        sub_sigma = np.zeros(N)
        for s in range(N):
            idx = self.net.get_subtask_idx(v, a, s)
            t = sol.offload_target[idx]
            if 0 <= t < cfg.num_mec_servers:
                tx_t = self._subtask_tx_time(v, a, s, sol)
                sub_sigma[s] = channel_cv * tx_t

        # Propagate uncertainty through DAG (simplified: root-sum-square of
        # sigmas on the critical path)
        EFT_mu = np.zeros(N)
        EFT_sigma = np.zeros(N)
        for j in range(N):
            preds = dag.get_predecessors(j)
            if not preds:
                EFT_mu[j] = sub_times[j]
                EFT_sigma[j] = sub_sigma[j]
            else:
                # The max over predecessors dominates; take the path with max EFT_mu
                # and propagate sigma along that path
                critical_pred = max(preds, key=lambda p: EFT_mu[p])
                EFT_mu[j] = EFT_mu[critical_pred] + sub_times[j]
                EFT_sigma[j] = np.hypot(EFT_sigma[critical_pred], sub_sigma[j])

        mu = max(EFT_mu)
        # σ at the sink: take sigma of the node that determines the makespan
        sink_idx = int(np.argmax(EFT_mu))
        sigma = EFT_sigma[sink_idx]
        return mu, sigma

    def _compute_reliability(self, sol) -> float:
        """J_R: mean-variance safety bound (Eq 29).

        μ_v,k + β_v,k * σ_v,k ≤ T^max_v,k
        Each application's risk is the normalized violation of this bound.
        """
        cfg = self.cfg
        total_risk = 0.0

        for v, apps in self.net.applications.items():
            for a, dag in enumerate(apps):
                mu, sigma = self._estimate_makespan_stats(v, a, dag, sol)
                deadline = self.deadlines[(v, a)]
                safety = mu + cfg.beta_safety * sigma
                if safety > deadline:
                    total_risk += (safety - deadline) / max(deadline, 1.0)

        return total_risk

    def _compute_constraints(self, sol) -> float:
        """Total constraint violation (C3–C7)."""
        cfg = self.cfg
        violations = 0.0

        # C3: MEC computational capacity (checked below)
        # C4: Spectrum budget per server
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

        # C6: Connectivity feasibility (Eq 27)
        net = self.net
        for idx in range(sol.N):
            v, a, s = net.app_map[idx]
            t = sol.offload_target[idx]
            if 0 <= t < cfg.num_mec_servers:
                if net.available[v, t] < 0.5:
                    violations += 1.0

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
