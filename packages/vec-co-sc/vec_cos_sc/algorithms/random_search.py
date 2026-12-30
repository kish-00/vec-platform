from __future__ import annotations
import numpy as np
from .base import AlgorithmBase
from ..models import Solution


class RandomSearch(AlgorithmBase):
    """Pure random search baseline. Samples uniformly, keeps Pareto front."""

    name = "RandomSearch"

    def __init__(self, env, evaluator, rng=None, pop_size: int = 80,
                 max_generations: int = 80):
        super().__init__(env, evaluator, rng)
        self.pop_size = pop_size
        self.max_generations = max_generations

    def run(self, verbose: bool = True):
        if verbose:
            print(f"  [RandomSearch] pop={self.pop_size} gens={self.max_generations}")
        all_sols: list[Solution] = []
        for gen in range(self.max_generations):
            for _ in range(self.pop_size):
                sol = Solution(self.env)
                sol.random_initialize(self.rng)
                self.evaluator.evaluate(sol)
                all_sols.append(sol)
            self.history_convergence.append(
                min(float(np.sum(s.objectives)) for s in all_sols)
            )
        pareto = self._nondominated(all_sols)
        if verbose:
            print(f"  [DONE] Pareto front size = {len(pareto)}")
        return pareto, self.history_convergence
