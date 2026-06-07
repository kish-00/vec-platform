"""MATD3 (Multi-Agent Twin Delayed DDPG).

Twin critics Q1, Q2 to reduce overestimation bias.
Delayed policy update: actor and target networks update every d step.
Target policy smoothing: noise added to target actions.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .maddpg import Actor, _layer_init
from .base import AlgorithmBase
from ..models import Solution
from ..utils.replay import ReplayBuffer
from ..utils.noise import GaussianNoise


class TwinCritic(nn.Module):
    def __init__(self, joint_obs_dim: int, joint_action_dim: int, hidden: int = 256):
        super().__init__()
        self.q1_fc1 = _layer_init(nn.Linear(joint_obs_dim + joint_action_dim, hidden))
        self.q1_fc2 = _layer_init(nn.Linear(hidden, hidden))
        self.q1_out = _layer_init(nn.Linear(hidden, 1))
        self.q2_fc1 = _layer_init(nn.Linear(joint_obs_dim + joint_action_dim, hidden))
        self.q2_fc2 = _layer_init(nn.Linear(hidden, hidden))
        self.q2_out = _layer_init(nn.Linear(hidden, 1))

    def forward(self, joint_obs: torch.Tensor, joint_action: torch.Tensor):
        x = torch.cat([joint_obs, joint_action], dim=-1)
        q1 = F.relu(self.q1_fc1(x))
        q1 = F.relu(self.q1_fc2(q1))
        q1 = self.q1_out(q1)
        q2 = F.relu(self.q2_fc1(x))
        q2 = F.relu(self.q2_fc2(q2))
        q2 = self.q2_out(q2)
        return q1, q2


class MATD3(AlgorithmBase):
    name = "MATD3"

    def __init__(self, env, evaluator, rng=None,
                 episodes: int = 200, max_steps: int = 10,
                 actor_lr: float = 1e-4, critic_lr: float = 1e-3,
                 gamma: float = 0.95, tau: float = 0.01,
                 policy_delay: int = 2, policy_noise: float = 0.2,
                 noise_clip: float = 0.5,
                 buffer_size: int = 50_000, batch_size: int = 64,
                 noise_sigma: float = 0.3, weights=None,
                 hidden: int = 128):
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
        self.critics = [TwinCritic(self.joint_obs_dim, self.joint_action_dim).to(self.device)
                        for _ in range(self.V)]
        self.target_critics = [TwinCritic(self.joint_obs_dim, self.joint_action_dim).to(self.device)
                               for _ in range(self.V)]

        for i in range(self.V):
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())
            self.target_critics[i].load_state_dict(self.critics[i].state_dict())

        self.actor_opts = [torch.optim.Adam(a.parameters(), lr=actor_lr) for a in self.actors]
        self.critic_opts = [torch.optim.Adam(c.parameters(), lr=critic_lr) for c in self.critics]

        self.replay = ReplayBuffer(buffer_size, self.V, self.obs_dim, self.action_dim)
        self.noise = [GaussianNoise(self.action_dim, sigma=noise_sigma) for _ in range(self.V)]

        self.episodes = episodes
        self.max_steps = max_steps
        self.gamma = gamma
        self.tau = tau
        self.policy_delay = policy_delay
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.batch_size = batch_size
        self.weights = weights if weights is not None else np.array([0.25] * 4)
        self.solution_cache: list[Solution] = []
        self._update_count = 0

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

        R = self.R
        for s in range(R):
            cached = self.rng.choice(self.cfg.num_services,
                                     size=self.cfg.max_storage_per_server, replace=False)
            for k in range(self.cfg.num_services):
                sol.y[(s, k)] = 1 if k in cached else 0

        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = sol.x[(v, k, i)]
                if 1 <= s <= R:
                    sol.f_alloc[(v, k, i)] = self.cfg.F_edge * 1e9 * 0.1
        for v in range(self.cfg.num_vehicles):
            for s in range(R):
                if self.env.availability.get((v, s, 0), 0) == 1:
                    sol.P_tx[(v, s)] = 0.5
                    sol.B_alloc[(v, s)] = self.cfg.B_vehicle_edge / self.cfg.num_vehicles
        return sol

    def _compute_reward(self, sol: Solution) -> float:
        self.evaluator.evaluate(sol)
        obj = sol.objectives
        norm = np.array([obj[0] / 1e11, obj[1] / 1e6, obj[2] / 1e3, obj[3] / 1e6])
        return float(-np.dot(self.weights, norm))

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

    def _soft_update(self, src, tgt):
        with torch.no_grad():
            for p, tp in zip(src.parameters(), tgt.parameters()):
                tp.data.mul_(1 - self.tau)
                tp.data.add_(self.tau * p.data)

    def run(self, verbose: bool = True):
        if verbose:
            print(f"  [MATD3]  episodes={self.episodes}  "
                  f"steps={self.max_steps}  delay={self.policy_delay}")
        for ep in range(self.episodes):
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

    def _update(self) -> None:
        self._update_count += 1
        obs_b, act_b, rew_b, next_obs_b, done_b = self.replay.sample(self.batch_size)
        obs_t = torch.from_numpy(obs_b).float()
        act_t = torch.from_numpy(act_b).float()
        rew_t = torch.from_numpy(rew_b).float()
        next_obs_t = torch.from_numpy(next_obs_b).float()
        done_t = torch.from_numpy(done_b).float()

        with torch.no_grad():
            next_actions = torch.zeros_like(act_t)
            for i in range(self.V):
                a = self.target_actors[i](next_obs_t[:, i, :])
                noise = (torch.randn_like(a) * self.policy_noise).clamp(
                    -self.noise_clip, self.noise_clip
                )
                next_actions[:, i, :] = (a + noise).clamp(-1.0, 1.0)
            joint_next_obs = next_obs_t.reshape(self.batch_size, -1)
            joint_next_act = next_actions.reshape(self.batch_size, -1)

        joint_obs = obs_t.reshape(self.batch_size, -1)
        joint_act = act_t.reshape(self.batch_size, -1)

        for i in range(self.V):
            with torch.no_grad():
                target_q1, target_q2 = self.target_critics[i](joint_next_obs, joint_next_act)
                target_q = torch.min(target_q1, target_q2)
                target = rew_t[:, i].unsqueeze(1) + self.gamma * (1.0 - done_t[:, i].unsqueeze(1)) * target_q

            q1, q2 = self.critics[i](joint_obs, joint_act)
            critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
            self.critic_opts[i].zero_grad()
            critic_loss.backward()
            self.critic_opts[i].step()

            if self._update_count % self.policy_delay == 0:
                new_actions = torch.zeros_like(act_t)
                for j in range(self.V):
                    new_actions[:, j, :] = self.actors[j](obs_t[:, j, :])
                joint_new_act = new_actions.reshape(self.batch_size, -1)
                actor_loss = -self.critics[i](joint_obs, joint_new_act)[0].mean()
                self.actor_opts[i].zero_grad()
                actor_loss.backward()
                self.actor_opts[i].step()
                self._soft_update(self.critics[i], self.target_critics[i])
                self._soft_update(self.actors[i], self.target_actors[i])
