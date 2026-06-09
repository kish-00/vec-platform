"""MADDPG (Multi-Agent Deep Deterministic Policy Gradient).

Each vehicle is an agent. Centralized critic, decentralized actors
(CTDE paradigm). Single-critic variant (cf. MATD3 twin-critic).
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MultiAgentRLBase


class Critic(nn.Module):
    def __init__(self, joint_obs_dim: int, joint_action_dim: int, hidden: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(joint_obs_dim + joint_action_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, joint_obs: torch.Tensor, joint_action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([joint_obs, joint_action], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class MADDPG(MultiAgentRLBase):
    """Multi-Agent DDPG — single-critic CTDE."""

    name = "MADDPG"

    def _make_critics(self, hidden: int):
        self.critics = [Critic(self.joint_obs_dim, self.joint_action_dim).to(self.device)
                        for _ in range(self.V)]
        self.target_critics = [Critic(self.joint_obs_dim, self.joint_action_dim).to(self.device)
                               for _ in range(self.V)]

    def _init_target_critic(self, agent_idx: int):
        self.target_critics[agent_idx].load_state_dict(self.critics[agent_idx].state_dict())

    def _make_critic_opts(self, lr: float) -> list:
        return [torch.optim.Adam(c.parameters(), lr=lr) for c in self.critics]

    def _update(self) -> None:
        obs_b, act_b, rew_b, next_obs_b, done_b = self.replay.sample(self.batch_size)
        obs_t = torch.from_numpy(obs_b).float()
        act_t = torch.from_numpy(act_b).float()
        rew_t = torch.from_numpy(rew_b).float()
        next_obs_t = torch.from_numpy(next_obs_b).float()
        done_t = torch.from_numpy(done_b).float()

        with torch.no_grad():
            next_actions = torch.zeros_like(act_t)
            for i in range(self.V):
                next_actions[:, i, :] = self.target_actors[i](next_obs_t[:, i, :])
            joint_next_obs = next_obs_t.reshape(self.batch_size, -1)
            joint_next_act = next_actions.reshape(self.batch_size, -1)

        for i in range(self.V):
            with torch.no_grad():
                target_q = self.target_critics[i](joint_next_obs, joint_next_act)
                target = rew_t[:, i].unsqueeze(1) + self.gamma * (1.0 - done_t[:, i].unsqueeze(1)) * target_q

            joint_obs = obs_t.reshape(self.batch_size, -1)
            joint_act = act_t.reshape(self.batch_size, -1)
            q = self.critics[i](joint_obs, joint_act)
            critic_loss = F.mse_loss(q, target)
            self.critic_opts[i].zero_grad()
            critic_loss.backward()
            self.critic_opts[i].step()

            new_actions = torch.zeros_like(act_t)
            for j in range(self.V):
                if j == i:
                    new_actions[:, j, :] = self.actors[j](obs_t[:, j, :])
                else:
                    with torch.no_grad():
                        new_actions[:, j, :] = self.actors[j](obs_t[:, j, :])
            joint_new_act = new_actions.reshape(self.batch_size, -1)
            actor_loss = -self.critics[i](joint_obs, joint_new_act).mean()
            self.actor_opts[i].zero_grad()
            actor_loss.backward()
            self.actor_opts[i].step()

            self._soft_update(self.critics[i], self.target_critics[i])
            self._soft_update(self.actors[i], self.target_actors[i])

    def _update(self) -> None:
        obs_b, act_b, rew_b, next_obs_b, done_b = self.replay.sample(self.batch_size)
        obs_t = torch.from_numpy(obs_b).float()
        act_t = torch.from_numpy(act_b).float()
        rew_t = torch.from_numpy(rew_b).float()
        next_obs_t = torch.from_numpy(next_obs_b).float()
        done_t = torch.from_numpy(done_b).float()

        with torch.no_grad():
            next_actions = torch.zeros_like(act_t)
            for i in range(self.V):
                next_actions[:, i, :] = self.target_actors[i](next_obs_t[:, i, :])
            joint_next_obs = next_obs_t.reshape(self.batch_size, -1)
            joint_next_act = next_actions.reshape(self.batch_size, -1)

        for i in range(self.V):
            with torch.no_grad():
                target_q = self.target_critics[i](joint_next_obs, joint_next_act)
                target = rew_t[:, i].unsqueeze(1) + self.gamma * (1.0 - done_t[:, i].unsqueeze(1)) * target_q
            joint_obs = obs_t.reshape(self.batch_size, -1)
            joint_act = act_t.reshape(self.batch_size, -1)
            q = self.critics[i](joint_obs, joint_act)
            critic_loss = F.mse_loss(q, target)
            self.critic_opts[i].zero_grad()
            critic_loss.backward()
            self.critic_opts[i].step()

            new_actions = torch.zeros_like(act_t)
            for j in range(self.V):
                if j == i:
                    new_actions[:, j, :] = self.actors[j](obs_t[:, j, :])
                else:
                    with torch.no_grad():
                        new_actions[:, j, :] = self.actors[j](obs_t[:, j, :])
            joint_new_act = new_actions.reshape(self.batch_size, -1)
            actor_loss = -self.critics[i](joint_obs, joint_new_act).mean()
            self.actor_opts[i].zero_grad()
            actor_loss.backward()
            self.actor_opts[i].step()

            self._soft_update(self.critics[i], self.target_critics[i])
            self._soft_update(self.actors[i], self.target_actors[i])
