"""MATD3 (Multi-Agent Twin Delayed DDPG).

Twin critics Q1, Q2 to reduce overestimation bias.
Delayed policy update: actor and target networks update every d step.
Target policy smoothing: noise added to target actions.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MultiAgentRLBase, _layer_init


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


class MATD3(MultiAgentRLBase):
    """Twin-critic CTDE with delayed policy updates and target smoothing."""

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
        super().__init__(env, evaluator, rng,
                         episodes=episodes, max_steps=max_steps,
                         actor_lr=actor_lr, critic_lr=critic_lr,
                         gamma=gamma, tau=tau,
                         buffer_size=buffer_size, batch_size=batch_size,
                         noise_sigma=noise_sigma, weights=weights,
                         hidden=hidden)
        self.policy_delay = policy_delay
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self._update_count = 0

    def _make_critics(self, hidden: int):
        self.critics = [TwinCritic(self.joint_obs_dim, self.joint_action_dim).to(self.device)
                        for _ in range(self.V)]
        self.target_critics = [TwinCritic(self.joint_obs_dim, self.joint_action_dim).to(self.device)
                               for _ in range(self.V)]

    def _init_target_critic(self, agent_idx: int):
        self.target_critics[agent_idx].load_state_dict(self.critics[agent_idx].state_dict())

    def _make_critic_opts(self, lr: float) -> list:
        return [torch.optim.Adam(c.parameters(), lr=lr) for c in self.critics]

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
                    if j == i:
                        new_actions[:, j, :] = self.actors[j](obs_t[:, j, :])
                    else:
                        with torch.no_grad():
                            new_actions[:, j, :] = self.actors[j](obs_t[:, j, :])
                joint_new_act = new_actions.reshape(self.batch_size, -1)
                actor_loss = -self.critics[i](joint_obs, joint_new_act)[0].mean()
                self.actor_opts[i].zero_grad()
                actor_loss.backward()
                self.actor_opts[i].step()

        # Critics update every step (standard TD3/MATD3)
        for i in range(self.V):
            self._soft_update(self.critics[i], self.target_critics[i])
        # Actor (policy) target updates are delayed (policy_delay)
        if self._update_count % self.policy_delay == 0:
            for i in range(self.V):
                self._soft_update(self.actors[i], self.target_actors[i])
