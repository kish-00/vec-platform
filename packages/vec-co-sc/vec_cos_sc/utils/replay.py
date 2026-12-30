from __future__ import annotations
import numpy as np


class ReplayBuffer:
    """O(1) ring-buffer replay store (numpy fancy-indexing)."""

    def __init__(self, capacity: int, num_agents: int, obs_dim: int, action_dim: int,
                 rng: np.random.Generator | None = None):
        self.capacity = capacity
        self.num_agents = num_agents
        self.obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, num_agents, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, num_agents), dtype=np.float32)
        self.dones = np.zeros((capacity, num_agents), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = rng if rng is not None else np.random.default_rng()

    def add(self, obs, actions, rewards, next_obs, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = actions
        self.rewards[self.ptr] = np.asarray(rewards, dtype=np.float32)
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (
            self.obs[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_obs[idx],
            self.dones[idx],
        )

    def __len__(self) -> int:
        return self.size
