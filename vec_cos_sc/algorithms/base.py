from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class AlgorithmBase(ABC):
    """Common interface for all CO-SC optimizers."""

    name: str = "Base"

    def __init__(self, env, evaluator, rng: np.random.Generator | None = None):
        self.env = env
        self.evaluator = evaluator
        self.rng = rng if rng is not None else np.random.default_rng(env.config.seed)
        self.history_convergence: list = []
        self.history_objectives: list = []

    @abstractmethod
    def run(self, verbose: bool = True) -> tuple:
        pass

    def _nondominated(self, sols: list) -> list:
        nd: list = []
        objs = np.array([s.objectives for s in sols if s.objectives is not None])
        valid = [s for s in sols if s.objectives is not None]
        for i, oi in enumerate(objs):
            dominated = False
            for j, oj in enumerate(objs):
                if i == j:
                    continue
                if np.all(oj <= oi) and np.any(oj < oi):
                    dominated = True
                    break
            if not dominated:
                nd.append(valid[i])
        return nd

    def _scalarize_population(self, sols: list, weights: np.ndarray) -> list:
        return sorted(
            [s for s in sols if s.objectives is not None],
            key=lambda s: float(np.dot(weights, s.objectives)),
        )
