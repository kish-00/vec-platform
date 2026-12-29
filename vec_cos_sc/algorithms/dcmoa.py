from __future__ import annotations
import numpy as np
from copy import deepcopy
from .base import AlgorithmBase
from ..models import Solution


class DCMOA(AlgorithmBase):
    """Dynamic Coevolutionary Multi-Objective Algorithm.

    Refactored from the reference paper (ESWA, 2025). Maintains subpopulations
    per objective plus a global archive, applies crossover + mutation, and
    uses NSGA-II-style non-dominated sorting + crowding distance.
    """

    name = "DCMOA"

    def __init__(self, env, evaluator, rng=None,
                 pop_size: int = 60, num_subpops: int = 4,
                 max_generations: int = 80, crossover_rate: float = 0.9,
                 mutation_rate: float = 0.1, archive_size: int = 100):
        super().__init__(env, evaluator, rng)
        self.pop_size = pop_size
        self.num_subpops = num_subpops
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.archive_size = archive_size
        self.archive: list[Solution] = []

    def run(self, verbose: bool = True):
        if verbose:
            print("=" * 70)
            print(f"  DCMOA  |  pop={self.pop_size}  gens={self.max_generations}")
            print("=" * 70)

        subpops = [self._init_subpop() for _ in range(self.num_subpops)]
        self.archive = []
        weights = self._balanced_weights()

        for gen in range(self.max_generations):
            new_subpops = []
            for sp_idx, sp in enumerate(subpops):
                offspring = self._generate(sp, sp_idx, gen)
                combined = sp + offspring
                new_subpops.append(
                    self._select_next_generation(combined, sp_idx, weights)
                )

            self._update_archive(new_subpops, weights)
            subpops = new_subpops

            best_scalar = min(
                float(np.dot(weights, s.objectives))
                for sp in subpops for s in sp if s.objectives is not None
            )
            self.history_convergence.append(best_scalar)
            self.history_objectives.append(
                np.array([s.objectives for sp in subpops for s in sp if s.objectives is not None])
            )

            if verbose and (gen + 1) % 10 == 0:
                print(f"  [gen {gen+1:3d}/{self.max_generations}]  "
                      f"archive={len(self.archive):3d}  best_scalar={best_scalar:.4e}")

        pareto = self._nondominated(self.archive)
        if verbose:
            print(f"  [DONE] Pareto front size = {len(pareto)}")
        return pareto, self.history_convergence

    def _init_subpop(self) -> list[Solution]:
        sp: list[Solution] = []
        for _ in range(self.pop_size):
            sol = Solution(self.env)
            sol.random_initialize(self.rng)
            self.evaluator.evaluate(sol)
            sp.append(sol)
        return sp

    def _balanced_weights(self) -> np.ndarray:
        return np.array([0.25, 0.25, 0.25, 0.25])

    def _generate(self, sp: list, sp_idx: int, gen: int) -> list[Solution]:
        n = self.pop_size
        offspring: list[Solution] = []
        n_div = n // 3
        n_mem = n // 3
        n_pre = n - n_div - n_mem

        for _ in range(n_div):
            sol = Solution(self.env)
            sol.random_initialize(self.rng)
            self.evaluator.evaluate(sol)
            offspring.append(sol)

        hist = sorted(self.archive, key=lambda s: float(np.sum(s.objectives)))
        for j in range(min(n_mem, len(hist))):
            child = self._crossover(hist[j], self.rng.choice(sp))
            child = self._mutate(child, rate=0.2)
            self.evaluator.evaluate(child)
            offspring.append(child)
        if len(hist) < n_mem:
            for _ in range(n_mem - len(hist)):
                sol = Solution(self.env)
                sol.random_initialize(self.rng)
                self.evaluator.evaluate(sol)
                offspring.append(sol)

        nd_hist = self._nondominated(hist[:min(50, len(hist))])
        for _ in range(n_pre):
            if nd_hist:
                parent = self.rng.choice(nd_hist)
                child = self._crossover(parent, self.rng.choice(sp))
            else:
                child = Solution(self.env)
                child.random_initialize(self.rng)
            child = self._mutate(child, rate=0.25)
            self.evaluator.evaluate(child)
            offspring.append(child)
        return offspring

    def _select_next_generation(self, combined: list, sp_idx: int,
                                 weights: np.ndarray) -> list[Solution]:
        valid = [s for s in combined if s.objectives is not None]
        if not valid:
            return combined[:self.pop_size]
        ranked = self._fast_nondominated_sort(valid)
        new_pop: list[Solution] = []
        for front in ranked:
            if len(new_pop) + len(front) <= self.pop_size:
                new_pop.extend(front)
            else:
                self._crowding_distance(front)
                front.sort(key=lambda s: s.crowding_distance, reverse=True)
                new_pop.extend(front[:self.pop_size - len(new_pop)])
                break
        return new_pop

    def _fast_nondominated_sort(self, sols: list) -> list:
        n = len(sols)
        S: list = [[] for _ in range(n)]
        dom_count = [0] * n
        rank = [0] * n
        # Map from solution object to its index (for O(1) lookup)
        sol_to_idx = {id(sol): i for i, sol in enumerate(sols)}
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
        while fronts[i]:
            next_front: list = []
            for p in fronts[i]:
                idx = sol_to_idx[id(p)]
                for q_idx in S[idx]:
                    dom_count[q_idx] -= 1
                    if dom_count[q_idx] == 0:
                        rank[q_idx] = i + 1
                        next_front.append(sols[q_idx])
            i += 1
            fronts.append(next_front)
        return [f for f in fronts if f]

    def _dominates(self, a: np.ndarray, b: np.ndarray) -> bool:
        # NaN guard: if either objective set contains NaN, solutions are
        # considered non-dominant w.r.t. each other (archive will not bloat)
        if np.any(np.isnan(a)) or np.any(np.isnan(b)):
            return False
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

    def _crossover(self, p1: Solution, p2: Solution) -> Solution:
        child = Solution(self.env)
        for k in p1.x:
            child.x[k] = p1.x[k] if self.rng.random() < 0.5 else p2.x[k]
        for k in p1.y:
            child.y[k] = p1.y[k] if self.rng.random() < 0.5 else p2.y[k]
        R = self.env.config.num_mec_servers
        for s in range(R):
            cached = [k for k in range(self.env.config.num_services) if child.y.get((s, k), 0) == 1]
            max_s = self.env.config.max_storage_per_server
            if len(cached) > max_s:
                keep = self.rng.choice(cached, size=max_s, replace=False)
                for k in cached:
                    child.y[(s, k)] = 1 if k in keep else 0
        for k in p1.f_alloc:
            a = self.rng.uniform(0.3, 0.7)
            child.f_alloc[k] = a * p1.f_alloc.get(k, 0) + (1 - a) * p2.f_alloc.get(k, 0)
        for k in p1.P_tx:
            a = self.rng.uniform(0.3, 0.7)
            child.P_tx[k] = a * p1.P_tx.get(k, 0) + (1 - a) * p2.P_tx.get(k, 0)
        for k in p1.B_alloc:
            a = self.rng.uniform(0.3, 0.7)
            child.B_alloc[k] = a * p1.B_alloc.get(k, 0) + (1 - a) * p2.B_alloc.get(k, 0)
        return child

    def _mutate(self, sol: Solution, rate: float = 0.1) -> Solution:
        R = self.env.config.num_mec_servers
        for key in list(sol.x.keys()):
            if self.rng.random() < rate:
                v, k, i = key
                choices = [0]
                for s in range(R):
                    if self.env.availability.get((v, s, 0), 0) == 1:
                        choices.append(s + 1)
                choices.append(R + 1)
                sol.x[key] = int(self.rng.choice(choices))
        for key in list(sol.f_alloc.keys()):
            if self.rng.random() < rate:
                sol.f_alloc[key] = float(self.rng.uniform(0.01, 0.1) * self.env.config.F_edge * 1e9)
        for key in list(sol.P_tx.keys()):
            if self.rng.random() < rate:
                sol.P_tx[key] = float(self.rng.uniform(0.1, self.env.config.P_max))
        return sol

    def _update_archive(self, subpops: list, weights: np.ndarray) -> None:
        flat = [s for sp in subpops for s in sp if s.objectives is not None]
        combined = self.archive + flat
        nd = self._nondominated(combined)
        if len(nd) > self.archive_size:
            for s in nd:
                s.crowding_distance = 0.0
            self._crowding_distance(nd)
            nd.sort(key=lambda s: s.crowding_distance, reverse=True)
            nd = nd[:self.archive_size]
        self.archive = nd
