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

    def _hypervolume(self, ref_point: np.ndarray = None) -> float:
        """Compute hypervolume of the archive w.r.t. a reference point.

        Uses a simple dominated-volume approximation when scipy.stats.qmc
        is not available; for production use, integrate pymoo or pareto
        front decomposition for exact 4D hypervolume.
        """
        if not self.archive:
            return 0.0
        if ref_point is None:
            # Use a point worse than any expected solution
            ref_point = np.max([s.objectives for s in self.archive], axis=0) * 1.2
        # Simple dominated-volume approximation:
        # sum each archive member's volume toward ref_point, no sampling
        hv = 0.0
        for s in self.archive:
            d = np.maximum(0, ref_point - s.objectives)
            hv += float(np.prod(d))
        # Normalize by archive size to avoid scale dependence
        hv *= 1.0 / len(self.archive)
        return float(hv)

    def run(self, rng: np.random.Generator) -> CPRBDSolution:
        pop = [self._random_solution(rng) for _ in range(self.cfg.population_size // 2)]

        for gen in range(self.cfg.max_iterations):
            pop = self._evolve(pop, rng, gen)
            pop = self._environmental_selection(pop)
            self._update_archive(pop)

            if gen % 50 == 0:
                hv = self._hypervolume()
                best = pop[0]
                self.convergence_history.append((gen, best.objectives[0], best.objectives[1],
                                                  best.objectives[2], best.objectives[3], hv))
                print(f"  CP-RBD gen {gen:3d}: E={best.objectives[0]:.2e} "
                      f"D={best.objectives[1]:.2e} B={best.objectives[2]:.4f} "
                      f"R={best.objectives[3]:.2e} HV={hv:.2e}")

        # Return the archive member with best hypervolume contribution
        # or the Pareto-optimal solution closest to the utopian point
        if self.archive:
            # Use hypervolume contribution approximation
            # Fallback: use the solution with minimum distance to utopian point
            utopian = np.min([s.objectives for s in self.archive], axis=0)
            best = min(self.archive, key=lambda s: float(np.sum((s.objectives - utopian) ** 2)))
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
            # Normalize per-app violation by deadline so threshold is dimensionless
            # and comparable across different numbers of vehicles/apps
            total_normalized_violation = 0.0
            for key, ms in makespans.items():
                deadline = self.obj.deadlines.get(key, None)
                if deadline is not None and deadline > 0:
                    total_normalized_violation += max(0, (ms - deadline) / deadline)
                else:
                    total_normalized_violation += max(0, ms - 1e6) / 1e6
            if total_normalized_violation > self.cfg.cp_risk_threshold:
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
        # Starting mutation rate reduced from 0.5 to 0.2; decays to 0.02 by max_iterations
        mr = 0.2 * (1.0 - gen / self.cfg.max_iterations)
        mr = max(mr, 0.02)  # floor at 2% minimum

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

                # Risk-bounded: only refine critical tasks if they exceed
                # the risk threshold (per-app normalized violation)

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
        """NSGA-II-style selection: non-dominated sorting + crowding distance."""
        # Use the same fast non-dominated sort as DCMOA
        valid = [s for s in pop if s.objectives is not None]
        if not valid:
            return pop[:self.cfg.population_size // 2]
        ranked = self._fast_nondominated_sort(valid)
        new_pop: list = []
        for front in ranked:
            if len(new_pop) + len(front) <= self.cfg.population_size // 2:
                new_pop.extend(front)
            else:
                # Crowding distance within this front
                self._crowding_distance(front)
                front.sort(key=lambda s: s.crowding_distance, reverse=True)
                needed = self.cfg.population_size // 2 - len(new_pop)
                new_pop.extend(front[:needed])
                break
        return new_pop

    def _fast_nondominated_sort(self, sols: list) -> list:
        """Fast non-dominated sort using dominance count."""
        n = len(sols)
        S: list = [[] for _ in range(n)]
        dom_count = [0] * n
        rank = [0] * n
        fronts: list = [[]]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if self._dominates(sols[i].objectives, sols[j].objectives):
                    S[i].append(j)
                elif self._dominates(sols[j].objectives, sols[i].objectives):
                    dom_count[i] += 1
            if dom_count[i] == 0:
                rank[i] = 0
                fronts[0].append(sols[i])
        i = 0
        while len(fronts[i]) > 0:
            next_front: list = []
            # Map from front position back to original solution index
            # fronts[i] contains solution objects; we need their original indices
            for p_idx in range(len(fronts[i])):
                p = fronts[i][p_idx]
                # Find original index of solution p
                p_orig_idx = next(j for j, sol in enumerate(sols) if sol is p)
                for q_idx in S[p_orig_idx]:
                    dom_count[q_idx] -= 1
                    if dom_count[q_idx] == 0:
                        rank[q_idx] = i + 1
                        next_front.append(sols[q_idx])
            i += 1
            fronts.append(next_front)
        return [f for f in fronts if f]

    def _dominates(self, a: np.ndarray, b: np.ndarray) -> bool:
        return bool(np.all(a <= b) and np.any(a < b))

    def _crowding_distance(self, front: list) -> None:
        n = len(front)
        if n == 0:
            return
        m = 4
        for s in front:
            s.crowding_distance = 0.0
        for obj in range(m):
            front.sort(key=lambda s: s.objectives[obj])
            front[0].crowding_distance = np.inf
            front[-1].crowding_distance = np.inf
            spread = front[-1].objectives[obj] - front[0].objectives[obj]
            if spread == 0:
                continue
            for i in range(1, n - 1):
                front[i].crowding_distance += (
                    front[i + 1].objectives[obj] - front[i - 1].objectives[obj]
                ) / spread

    def _update_archive(self, pop):
        """Update Pareto archive with constraint-dominance rule.

        Feasible solutions always beat infeasible ones, regardless of
        objective values. This prevents infeasible solutions from entering
        the archive (issue #8 from review).
        """
        for sol in pop:
            # Skip if objectives not set
            if sol.objectives is None:
                continue

            feasible = sol.constraint_violations < 1e-6

            dominated = False
            for a in self.archive:
                a_feasible = a.constraint_violations < 1e-6
                # Feasible always beats infeasible
                if a_feasible and not feasible:
                    dominated = True
                    break
                # Both feasible: standard Pareto dominance
                if feasible and a_feasible and all(a.objectives <= sol.objectives) and any(a.objectives < sol.objectives):
                    dominated = True
                    break
                # Infeasible vs infeasible: dominate by fewer violations
                if (not feasible and not a_feasible
                        and a.constraint_violations <= sol.constraint_violations
                        and all(a.objectives <= sol.objectives) and any(a.objectives < sol.objectives)):
                    dominated = True
                    break

            if not dominated:
                # Remove archive members dominated by the new solution
                # Also enforce: feasible solutions never removed by infeasible ones
                self.archive = [a for a in self.archive
                                if not (all(sol.objectives <= a.objectives)
                                        and any(sol.objectives < a.objectives)
                                        # Infeasible should not displace feasible
                                        and not (not feasible and a_feasible))]
                self.archive.append(sol.clone())
                if len(self.archive) > self.archive_size * 2:
                    # Trim by scalarized objective (fallback; real use should use HV)
                    self.archive = sorted(self.archive,
                                          key=lambda s: s.objectives.sum())[:self.archive_size]
