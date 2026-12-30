from __future__ import annotations
import numpy as np


class ObjectiveEvaluator:
    """Computes J_E, J_D, J_B, J_R for a Solution.

    Equations follow the reference paper (ESWA, 2025):
      J_E   Eq.(15, 36-38)   energy
      J_D   Eq.(10)           end-to-end delay per DAG
      J_B   Eq.(19, 39-41)   load balance across MEC servers
      J_R   Eq.(20, 28-29)   chance-constraint reliability risk
    """

    def __init__(self, env):
        self.env = env

    def evaluate(self, sol) -> np.ndarray:
        sol.objectives = np.array([
            self.evaluate_energy(sol),
            self.evaluate_delay(sol),
            self.evaluate_load_balance(sol),
            self.evaluate_reliability(sol),
        ], dtype=np.float64)
        sol.constraint_violations = self.evaluate_constraints(sol)
        return sol.objectives

    def _transmission_rate(self, v: int, s_idx: int, sol) -> float:
        cfg = self.env.config
        if self.env.availability.get((v, s_idx, 0), 0) == 0:
            return 1e3
        P = sol.P_tx.get((v, s_idx), 0.1)
        B = sol.B_alloc.get((v, s_idx), cfg.B_vehicle_edge / max(1, cfg.num_vehicles))

        # Path loss: h = path_loss_const / dist^path_loss_exp
        rsu_x, rsu_y = cfg.rsu_positions[s_idx]
        vx, vy = self.env.vehicle_positions[v]
        dist = max(np.hypot(vx - rsu_x, vy - rsu_y), 1.0)
        pl = cfg.path_loss_const / (dist ** cfg.path_loss_exp)

        # Inter-vehicle interference I_v,s (Eq 4)
        interference = 0.0
        for v2 in range(cfg.num_vehicles):
            if v2 != v:
                P2 = sol.P_tx.get((v2, s_idx), 0.0)
                if P2 > 0:
                    v2x, v2y = self.env.vehicle_positions[v2]
                    d2 = max(np.hypot(v2x - rsu_x, v2y - rsu_y), 1.0)
                    pl2 = cfg.path_loss_const / (d2 ** cfg.path_loss_exp)
                    interference += P2 * pl2

        sinr = (P * pl) / (interference + cfg.sigma2 + 1e-12)
        return float(B * np.log2(1.0 + sinr))

    @staticmethod
    def _nearest_rsu(v: int, env) -> int:
        cfg = env.config
        vx, vy = env.vehicle_positions[v]
        best_idx, best_dist = 0, float("inf")
        for r in range(cfg.num_mec_servers):
            rx, ry = cfg.rsu_positions[r]
            d = np.hypot(vx - rx, vy - ry)
            if d < best_dist and env.availability.get((v, r, 0), 0) == 1:
                best_dist = d
                best_idx = r
        return best_idx

    def _subtask_time(self, v: int, k: int, i: int, sol) -> tuple:
        cfg = self.env.config
        s = sol.x[(v, k, i)]
        dag = self.env.vehicle_tasks[(v, k)]
        D = dag.subtask_data[i]
        C = dag.subtask_cpu_cycles[i]

        if s == 0:
            T = C / (cfg.F_local * 1e9)
        elif 1 <= s <= cfg.num_mec_servers:
            s_idx = s - 1
            R_rate = self._transmission_rate(v, s_idx, sol)
            f_alloc = max(sol.f_alloc.get((v, k, i), cfg.F_edge * 1e9 * 0.05), 1e6)
            service_type = dag.service_type
            y_cached = sol.y.get((s_idx, service_type), 0)
            T = D / R_rate + (1 - y_cached) * (cfg.service_data_size / cfg.B_edge_cloud) + C / f_alloc
        else:
            s_idx = self._nearest_rsu(v, self.env)
            R_rate = self._transmission_rate(v, s_idx, sol)
            T = D / R_rate + D / cfg.B_edge_cloud + C / (cfg.F_cloud * 1e9)
        return T, C

    def _compute_dag_completion(self, v: int, k: int, dag, sol) -> float:
        order = dag.topological_order()
        finish = {i: 0.0 for i in range(dag.num_subtasks)}
        for i in order:
            preds = [u for (u, j) in dag.precedence if j == i]
            start = max((finish[p] for p in preds), default=0.0)
            t, _ = self._subtask_time(v, k, i, sol)
            finish[i] = start + t
        return max(finish.values()) if finish else 0.0

    def evaluate_energy(self, sol) -> float:
        cfg = self.env.config
        total = 0.0
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = sol.x[(v, k, i)]
                D = dag.subtask_data[i]
                C = dag.subtask_cpu_cycles[i]
                if s == 0:
                    E = cfg.kappa * (cfg.F_local * 1e9) ** 2 * C
                elif 1 <= s <= cfg.num_mec_servers:
                    s_idx = s - 1
                    f_alloc = max(sol.f_alloc.get((v, k, i), cfg.F_edge * 1e9 * 0.05), 1e6)
                    E_cmp = cfg.kappa * f_alloc ** 2 * C
                    P = sol.P_tx.get((v, s_idx), 0.1)
                    R_rate = self._transmission_rate(v, s_idx, sol)
                    E_tx = P * D / max(R_rate, 1.0)
                    E = E_cmp + E_tx
                else:
                    s_idx = self._nearest_rsu(v, self.env)
                    P = sol.P_tx.get((v, s_idx), 0.1)
                    R_rate = self._transmission_rate(v, s_idx, sol)
                    E_tx = P * D / max(R_rate, 1.0)
                    E = E_tx  # cloud: vehicle pays only for transmission
                total += E
        return float(total)

    def evaluate_delay(self, sol) -> float:
        total = 0.0
        for (v, k), dag in self.env.vehicle_tasks.items():
            total += self._compute_dag_completion(v, k, dag, sol)
        return float(total)

    def evaluate_load_balance(self, sol) -> float:
        cfg = self.env.config
        R = cfg.num_mec_servers
        servers: list[int] = []
        allocs: list[float] = []
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = sol.x[(v, k, i)]
                if 1 <= s <= R:
                    servers.append(s - 1)
                    allocs.append(sol.f_alloc.get(
                        (v, k, i), cfg.F_edge * 1e9 * 0.05
                    ))
        U = np.zeros(R, dtype=np.float64)
        if servers:
            np.add.at(U, servers, allocs)
        F_edge_max = self.env.F_edge_max
        U = U / F_edge_max
        U_bar = float(np.mean(U))
        return float(np.sum((U - U_bar) ** 2))

    def evaluate_reliability(self, sol) -> float:
        cfg = self.env.config
        total = 0.0
        for (v, k), dag in self.env.vehicle_tasks.items():
            T_dag = self._compute_dag_completion(v, k, dag, sol)
            num_edge = sum(
                1 for i in range(dag.num_subtasks)
                if 1 <= sol.x[(v, k, i)] <= cfg.num_mec_servers
            )
            sigma = 0.05 * T_dag + 0.01 * num_edge * T_dag
            mu = T_dag
            Tmax = cfg.max_task_delay
            safety = mu + cfg.beta_safety * sigma
            risk = max(0.0, safety - Tmax) / Tmax
            total += risk
        return float(total)

    def evaluate_constraints(self, sol) -> float:
        cfg = self.env.config
        R = cfg.num_mec_servers
        violations = 0.0

        # C3: per-server CPU
        server_load = np.zeros(R)
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = sol.x[(v, k, i)]
                if 1 <= s <= R:
                    server_load[s - 1] += sol.f_alloc.get((v, k, i), 0.0)
        for s in range(R):
            if server_load[s] > self.env.F_edge_max[s]:
                violations += (server_load[s] - self.env.F_edge_max[s]) / self.env.F_edge_max[s]

        # C4: per-server bandwidth
        for s in range(R):
            total_bw = sum(
                sol.B_alloc.get((v, s), 0.0)
                for v in range(cfg.num_vehicles)
            )
            if total_bw > cfg.B_vehicle_edge:
                violations += (total_bw - cfg.B_vehicle_edge) / cfg.B_vehicle_edge

        # C5: max transmission power
        for v in range(cfg.num_vehicles):
            for s in range(R):
                if sol.P_tx.get((v, s), 0.0) > cfg.P_max:
                    violations += (sol.P_tx[(v, s)] - cfg.P_max) / cfg.P_max

        # C6: cached services per server
        for s in range(R):
            cached_count = sum(sol.y.get((s, k), 0) for k in range(cfg.num_services))
            if cached_count > cfg.max_storage_per_server:
                violations += cached_count - cfg.max_storage_per_server

        return float(violations)

    def weighted_objective(self, sol, weights: np.ndarray) -> float:
        if sol.objectives is None:
            self.evaluate(sol)
        return float(np.dot(weights, sol.objectives))

    @staticmethod
    def normalize_weights(weights: np.ndarray) -> np.ndarray:
        s = float(np.sum(weights))
        return weights / s if s > 0 else np.array([0.25] * 4)
