import numpy as np
from ..config import RBDSimulationConfig
from ..models import VECNetwork, CPRBDSolution
from ..objectives import ObjectiveCalculator


class CPRBD:
    """Critical-Path and Risk-Bounded Decomposition algorithm.

    Steps:
    1. For each DAG, compute critical path under current resource allocation.
    2. Identify risk-bounded tasks (deadline violation risk > threshold).
    3. Decompose: critical+risky tasks → minimize delay; others → minimize energy.
    4. Jointly allocate CPU freq, power, bandwidth via iterative refinement.
    5. Maintain Pareto archive for multi-objective trade-off.
    """

    def __init__(self, config: RBDSimulationConfig, network: VECNetwork,
                 obj_calc: ObjectiveCalculator):
        self.cfg = config
        self.net = network
        self.obj = obj_calc
        self.V = config.num_vehicles
        self.R = config.num_mec_servers
        self.N = network.total_subtasks

        # Pareto archive
        self.archive = []
        self.archive_size = config.population_size

        # Convergence log: [(gen, energy, delay, balance, reliability), ...]
        self.convergence_history = []

    def run(self, rng: np.random.Generator) -> CPRBDSolution:
        pop = [self._random_solution(rng) for _ in range(self.cfg.population_size // 2)]

        for gen in range(self.cfg.max_iterations):
            pop = self._evolve(pop, rng, gen)
            pop = self._environmental_selection(pop)
            self._update_archive(pop)

            if gen % 50 == 0:
                best = pop[0]
                self.convergence_history.append((gen, best.objectives[0], best.objectives[1],
                                                  best.objectives[2], best.objectives[3]))
                print(f"  CP-RBD gen {gen:3d}: E={best.objectives[0]:.2e} "
                      f"D={best.objectives[1]:.2e} B={best.objectives[2]:.4f} "
                      f"R={best.objectives[3]:.2e}")

        if self.archive:
            best = min(self.archive, key=lambda s: s.objectives[0])
        else:
            best = min(pop, key=lambda s: s.objectives[0])
        return best

    def _random_solution(self, rng) -> CPRBDSolution:
        sol = CPRBDSolution(self.cfg, self.N)
        sol.random_initialize(self.net, rng)
        self.obj.evaluate(sol)
        return sol

    def _evolve(self, pop, rng, gen) -> list:
        offspring = []

        # Decompose population into sub-populations
        delay_group = []
        energy_group = []

        for sol in pop:
            makespans = self.obj.compute_per_app_makespan(sol)
            total_violation = sum(
                max(0, ms - self.obj.deadlines.get(key, 1e6))
                for key, ms in makespans.items()
            )
            if total_violation > self.cfg.cp_risk_threshold:
                delay_group.append(sol)
            else:
                energy_group.append(sol)

        if not delay_group:
            delay_group = [pop[0]]
        if not energy_group:
            energy_group = [pop[-1]]

        # Generate offspring from each group
        for _ in range(len(pop) // 2):
            if rng.random() < 0.5 and len(delay_group) >= 2:
                p1, p2 = rng.choice(delay_group, 2, replace=False)
                child = self._crossover(p1, p2, rng)
            elif len(energy_group) >= 2:
                p1, p2 = rng.choice(energy_group, 2, replace=False)
                child = self._crossover(p1, p2, rng)
            else:
                p1, p2 = rng.choice(pop, 2, replace=False)
                child = self._crossover(p1, p2, rng)

            self._mutate(child, rng, gen)
            self._apply_critical_path_refinement(child)
            self.obj.evaluate(child)
            offspring.append(child)

        return pop + offspring

    def _crossover(self, p1: CPRBDSolution, p2: CPRBDSolution,
                   rng) -> CPRBDSolution:
        child = CPRBDSolution(self.cfg, self.N)

        for i in range(self.N):
            if rng.random() < 0.5:
                child.offload_target[i] = p1.offload_target[i]
                child.cpu_freq[i] = p1.cpu_freq[i]
            else:
                child.offload_target[i] = p2.offload_target[i]
                child.cpu_freq[i] = p2.cpu_freq[i]

        for v in range(self.V):
            for r in range(self.R):
                if rng.random() < 0.5:
                    child.P_tx[v, r] = p1.P_tx[v, r]
                    child.B_alloc[v, r] = p1.B_alloc[v, r]
                else:
                    child.P_tx[v, r] = p2.P_tx[v, r]
                    child.B_alloc[v, r] = p2.B_alloc[v, r]

        return child

    def _mutate(self, sol: CPRBDSolution, rng, gen: float):
        mr = 0.5 * (1.0 - gen / self.cfg.max_iterations)

        for i in range(self.N):
            if rng.random() < mr:
                v, a, s = self.net.app_map[i]
                avail = [r for r in range(self.R)
                         if self.net.available[v, r] > 0]
                choices = [-1] + avail + [self.R]
                sol.offload_target[i] = int(rng.choice(choices))
                sol.cpu_freq[i] = rng.uniform(0.5, 1.0) * (
                    self.cfg.F_local if sol.offload_target[i] == -1
                    else self.cfg.F_edge
                )

        for v in range(self.V):
            for r in range(self.R):
                if rng.random() < mr:
                    sol.P_tx[v, r] = rng.uniform(0.1, self.cfg.P_max)
                    sol.B_alloc[v, r] = rng.uniform(
                        1e6, self.cfg.B_vehicle_edge / self.V
                    )

    def _apply_critical_path_refinement(self, sol: CPRBDSolution):
        """Refine offloading decisions for critical-path tasks."""
        for v, apps in self.net.applications.items():
            for a, dag in enumerate(apps):
                N = dag.num_subtasks
                sub_times = np.array([
                    self._compute_time_at_idx(sol, v, a, s)
                    for s in range(N)
                ])

                cp, _ = dag.compute_critical_path(sub_times)

                for s in cp:
                    idx = self.net.get_subtask_idx(v, a, s)
                    t = sol.offload_target[idx]

                    if t == -1 and self.net.available[v].any():
                        best_r = int(np.argmax(self.net.available[v]))
                        sol.offload_target[idx] = best_r
                        sol.cpu_freq[idx] = self.cfg.F_edge * 0.8

                for s in range(N):
                    if s not in cp:
                        idx = self.net.get_subtask_idx(v, a, s)
                        slack = dag._slack[s] if hasattr(dag, '_slack') else 0
                        if slack > 0.1 and sol.offload_target[idx] >= 0:
                            sol.offload_target[idx] = -1
                            sol.cpu_freq[idx] = self.cfg.F_local * 0.5

    def _compute_time_at_idx(self, sol, v, a, s) -> float:
        dag = self.net.applications[v][a]
        idx = self.net.get_subtask_idx(v, a, s)
        t = sol.offload_target[idx]
        C = dag.workload[s] * 1e9

        if t == -1:
            return C / (max(sol.cpu_freq[idx], 0.1) * 1e9)
        elif t == self.R:
            return C / (self.cfg.F_cloud * 1e9)
        else:
            r = t
            P = max(sol.P_tx[v, r], 0.01)
            B = max(sol.B_alloc[v, r], 1e6)
            rate = self.net.compute_channel_rate(v, r, P, B)
            D = dag.data_size[s] * 1e6
            tx_t = D / max(rate, 1e3)
            comp_t = C / (max(sol.cpu_freq[idx], 0.1) * 1e9)
            return tx_t + comp_t

    def _environmental_selection(self, pop) -> list:
        return sorted(pop, key=lambda s: s.objectives.sum())[:self.cfg.population_size // 2]

    def _update_archive(self, pop):
        for sol in pop:
            dominated = False
            for a in self.archive:
                if all(a.objectives <= sol.objectives) and any(a.objectives < sol.objectives):
                    dominated = True
                    break
            if not dominated:
                self.archive = [a for a in self.archive
                                if not (all(sol.objectives <= a.objectives)
                                        and any(sol.objectives < a.objectives))]
                self.archive.append(sol.clone())
                if len(self.archive) > self.archive_size * 2:
                    self.archive = sorted(self.archive,
                                          key=lambda s: s.objectives.sum())[:self.archive_size]
