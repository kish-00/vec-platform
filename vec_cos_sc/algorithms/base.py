from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
import torch
import torch.nn as nn

from ..models import Solution
from ..utils.replay import ReplayBuffer
from ..utils.noise import GaussianNoise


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


def _layer_init(layer: nn.Linear, std: float = np.sqrt(2.0)) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.zeros_(layer.bias)
    return layer


class Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.fc1 = _layer_init(nn.Linear(obs_dim, hidden))
        self.fc2 = _layer_init(nn.Linear(hidden, hidden))
        self.out = _layer_init(nn.Linear(hidden, action_dim), std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.tanh(self.out(x))


class RunningNormalizer:
    """Tracks running mean and variance of a scalar signal (Welford)."""

    def __init__(self, epsilon: float = 1e-8):
        self.mean = 0.0
        self.M2 = 0.0
        self.count = 0.0
        self.epsilon = epsilon

    def update(self, x: float) -> None:
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.M2 += delta * delta2

    def var(self) -> float:
        return self.M2 / max(self.count, 1.0)

    def normalize(self, x: float) -> float:
        if self.count < 2:
            return float(x - self.mean)
        std = np.sqrt(self.var()) + self.epsilon
        return float((x - self.mean) / std)


class MultiAgentRLBase(AlgorithmBase):
    """Shared base for MADDPG and MATD3.

    Factorises ~80% duplicated code: observation generation, action-to-solution
    conversion, reward computation, action selection, soft updates, and the
    main run loop. Subclasses override _make_critics() and _update().
    """

    def __init__(self, env, evaluator, rng=None,
                 episodes: int = 200, max_steps: int = 10,
                 actor_lr: float = 1e-4, critic_lr: float = 1e-3,
                 gamma: float = 0.95, tau: float = 0.01,
                 buffer_size: int = 50_000, batch_size: int = 64,
                 noise_sigma: float = 0.3, weights=None,
                 hidden: int = 128,
                 normalize_reward: bool = True):
        super().__init__(env, evaluator, rng)
        self.cfg = env.config
        self.V = self.cfg.num_vehicles
        self.R = self.cfg.num_mec_servers
        self.action_dim = self.R + 2
        self.obs_dim = 2 + 3 * self.R
        self.joint_obs_dim = self.V * self.obs_dim
        self.joint_action_dim = self.V * self.action_dim

        self.device = torch.device("cpu")
        self.actors = [Actor(self.obs_dim, self.action_dim, hidden).to(self.device)
                       for _ in range(self.V)]
        self.target_actors = [Actor(self.obs_dim, self.action_dim, hidden).to(self.device)
                              for _ in range(self.V)]

        self._make_critics(hidden)  # subclass hook

        for i in range(self.V):
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())
            self._init_target_critic(i)

        self.actor_opts = [torch.optim.Adam(a.parameters(), lr=actor_lr) for a in self.actors]
        self.critic_opts = self._make_critic_opts(critic_lr)

        self.replay = ReplayBuffer(buffer_size, self.V, self.obs_dim, self.action_dim, rng=self.rng)
        self.noise = [GaussianNoise(self.action_dim, sigma=noise_sigma, rng=self.rng)
                      for _ in range(self.V)]

        self.episodes = episodes
        self.max_steps = max_steps
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.weights = weights if weights is not None else np.array([0.25] * 4)
        self.solution_cache: list[Solution] = []
        self.reward_normalizer = RunningNormalizer() if normalize_reward else None

    # ---- subclass hooks ----
    def _make_critics(self, hidden: int):
        raise NotImplementedError

    def _init_target_critic(self, agent_idx: int):
        raise NotImplementedError

    def _make_critic_opts(self, lr: float) -> list:
        raise NotImplementedError

    # ---- shared methods ----
    def _get_obs(self, v: int) -> np.ndarray:
        vx, vy = self.env.vehicle_positions[v]
        rsu_dists = np.array([
            float(np.hypot(vx - rx, vy - ry))
            for (rx, ry) in self.cfg.rsu_positions
        ], dtype=np.float32) / 1000.0
        availability = np.array([
            float(self.env.availability.get((v, s, 0), 0))
            for s in range(self.R)
        ], dtype=np.float32)
        server_loads = np.zeros(self.R, dtype=np.float32)
        if self.solution_cache:
            last = self.solution_cache[-1]
            for (vv, kk), dag in self.env.vehicle_tasks.items():
                for i in range(dag.num_subtasks):
                    s = last.x.get((vv, kk, i), 0)
                    if 1 <= s <= self.R:
                        server_loads[s - 1] += 1.0
            total = max(1.0, float(np.sum(server_loads)))
            server_loads = server_loads / total
        v_normalized = np.array([vx, vy], dtype=np.float32) / 1000.0
        return np.concatenate([v_normalized, rsu_dists, availability, server_loads]).astype(np.float32)

    def _action_to_solution(self, actions: np.ndarray) -> Solution:
        sol = Solution(self.env)
        for (v, k), dag in self.env.vehicle_tasks.items():
            logits = actions[v]
            for i in range(dag.num_subtasks):
                mask = np.ones(self.action_dim, dtype=bool)
                mask[0] = True
                mask[self.R + 1] = True
                for s in range(self.R):
                    mask[s + 1] = self.env.availability.get((v, s, 0), 0) == 1
                masked = np.where(mask, logits, -1e9)
                sol.x[(v, k, i)] = int(np.argmax(masked))

        for s in range(self.R):
            cached = self.rng.choice(self.cfg.num_services,
                                     size=self.cfg.max_storage_per_server, replace=False)
            for k in range(self.cfg.num_services):
                sol.y[(s, k)] = 1 if k in cached else 0

        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = sol.x[(v, k, i)]
                if 1 <= s <= self.R:
                    sol.f_alloc[(v, k, i)] = self.cfg.F_edge * 1e9 * 0.1

        for v in range(self.cfg.num_vehicles):
            for s in range(self.R):
                if self.env.availability.get((v, s, 0), 0) == 1:
                    sol.P_tx[(v, s)] = 0.5
                    sol.B_alloc[(v, s)] = self.cfg.B_vehicle_edge / self.cfg.num_vehicles
        return sol

    def _compute_reward(self, sol: Solution) -> float:
        self.evaluator.evaluate(sol)
        obj = sol.objectives
        norm = np.array([
            obj[0] / 1e11, obj[1] / 1e6, obj[2] / 1e3, obj[3] / 1e6,
        ])
        reward = float(-np.dot(self.weights, norm))
        if self.reward_normalizer is not None:
            self.reward_normalizer.update(reward)
            reward = self.reward_normalizer.normalize(reward)
        return reward

    def _select_actions(self, obs: np.ndarray, explore: bool) -> np.ndarray:
        actions = np.zeros((self.V, self.action_dim), dtype=np.float32)
        with torch.no_grad():
            for i in range(self.V):
                o = torch.from_numpy(obs[i]).float().unsqueeze(0)
                a = self.actors[i](o).squeeze(0).cpu().numpy()
                if explore:
                    a = a + self.noise[i].sample()
                actions[i] = np.clip(a, -1.0, 1.0)
        return actions

    def _soft_update(self, src: nn.Module, tgt: nn.Module) -> None:
        with torch.no_grad():
            for p, tp in zip(src.parameters(), tgt.parameters()):
                tp.data.mul_(1 - self.tau)
                tp.data.add_(self.tau * p.data)

    def run(self, verbose: bool = True):
        if verbose:
            print(f"  [{self.name}]  episodes={self.episodes}  "
                  f"steps={self.max_steps}")
        for ep in range(self.episodes):
            self.solution_cache.clear()
            obs = np.array([self._get_obs(v) for v in range(self.V)], dtype=np.float32)
            ep_reward = 0.0
            best_sol = None
            best_scalar = float("inf")
            for t in range(self.max_steps):
                actions = self._select_actions(obs, explore=True)
                sol = self._action_to_solution(actions)
                self.solution_cache.append(sol)
                reward = self._compute_reward(sol)
                if sol.objectives is not None:
                    scalar = float(np.sum(sol.objectives))
                    if scalar < best_scalar:
                        best_scalar = scalar
                        best_sol = sol.clone()
                next_obs = np.array([self._get_obs(v) for v in range(self.V)], dtype=np.float32)
                self.replay.add(obs, actions, [reward] * self.V, next_obs, False)
                obs = next_obs
                ep_reward += reward

                if len(self.replay) >= self.batch_size:
                    self._update()

            self.history_convergence.append(best_scalar if best_scalar != float("inf") else 0.0)
            if verbose and (ep + 1) % 20 == 0:
                print(f"  [ep {ep+1:3d}/{self.episodes}]  "
                      f"ep_reward={ep_reward:+.3f}  best={best_scalar:.3e}")

        if best_sol is not None:
            self.evaluator.evaluate(best_sol)
            return [best_sol], self.history_convergence
        return [], self.history_convergence

    @abstractmethod
    def _update(self) -> None:
        raise NotImplementedError
