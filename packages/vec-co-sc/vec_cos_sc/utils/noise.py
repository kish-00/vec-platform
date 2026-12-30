from __future__ import annotations
import numpy as np


class GaussianNoise:
    """Decaying Gaussian exploration noise for DDPG-style agents."""

    def __init__(self, dim: int, mu: float = 0.0, sigma: float = 0.3,
                 sigma_min: float = 0.05, decay: float = 0.995,
                 rng: np.random.Generator | None = None):
        self.dim = dim
        self.mu = mu
        self.sigma = sigma
        self.sigma_min = sigma_min
        self.decay = decay
        self.rng = rng if rng is not None else np.random.default_rng()

    def sample(self) -> np.ndarray:
        noise = self.rng.normal(self.mu, self.sigma, self.dim)
        self.sigma = max(self.sigma_min, self.sigma * self.decay)
        return noise.astype(np.float32)

    def reset(self) -> None:
        self.sigma = max(self.sigma_min, self.sigma)
