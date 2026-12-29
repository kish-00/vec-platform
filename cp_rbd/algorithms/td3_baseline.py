"""TD3 baseline with proper PyTorch gradient updates.

Previously used numpy dict-based "networks" that never performed gradient
descent — Q-values were computed but no optimizer stepped the weights.
This version ports to PyTorch with Adam optimizers and correct TD3 updates.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import RBDSimulationConfig
from ..models import VECNetwork, CPRBDSolution
from ..objectives import ObjectiveCalculator


def _layer_init(layer: nn.Linear, std: float = np.sqrt(2.0)) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.zeros_(layer.bias)
    return layer


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.fc1 = _layer_init(nn.Linear(state_dim, hidden))
        self.fc2 = _layer_init(nn.Linear(hidden, hidden))
        self.out = _layer_init(nn.Linear(hidden, action_dim), std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.out(x))


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.fc1 = _layer_init(nn.Linear(state_dim + action_dim, hidden))
        self.fc2 = _layer_init(nn.Linear(hidden, hidden))
        self.out = _layer_init(nn.Linear(hidden, 1))

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, action], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class ReplayBuffer:
    """Fixed-capacity replay buffer for TD3 transitions."""

    def __init__(self, capacity: int, state_dim: int, action_dim: int,
                 rng: np.random.Generator):
        self.capacity = capacity
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = rng

    def add(self, s, a, r, s2):
        idx = self.ptr
        self.state[idx] = s
        self.action[idx] = a
        self.reward[idx] = r
        self.next_state[idx] = s2
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {
            's1': self.state[idx],
            'a': self.action[idx],
            'r': self.reward[idx],
            's2': self.next_state[idx],
        }

    def __len__(self):
        return self.size


class TD3Baseline:
    """Baseline 5: Twin Delayed DDPG (TD3) for continuous offloading control.

    State = [pos(2) + avail_mask(R) + server_loads(R)]
    Action = [offload_bias(V) + cpu_bias(V) + power(V*R) + bw_frac(V*R)]
    """

    def __init__(self, config: RBDSimulationConfig, network: VECNetwork,
                 obj_calc: ObjectiveCalculator):
        self.cfg = config
        self.net = network
        self.obj = obj_calc
        self.V = config.num_vehicles
        self.R = config.num_mec_servers
        self.N = network.total_subtasks

        state_dim = 2 + self.R + self.R
        act_dim = self.V + self.V + self.V * self.R + self.V * self.R
        self.s_dim = state_dim
        self.a_dim = act_dim

        self.device = torch.device("cpu")
        self.actor = Actor(state_dim, act_dim).to(self.device)
        self.actor_target = Actor(state_dim, act_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic1 = Critic(state_dim, act_dim).to(self.device)
        self.critic1_target = Critic(state_dim, act_dim).to(self.device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())

        self.critic2 = Critic(state_dim, act_dim).to(self.device)
        self.critic2_target = Critic(state_dim, act_dim).to(self.device)
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(),
                                          lr=config.td3_learning_rate)
        self.critic_opt = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=config.td3_learning_rate,
        )

        self.batch_size = config.td3_batch_size
        self.tau = config.td3_tau
        self.policy_noise = config.td3_policy_noise
        self.noise_clip = config.td3_noise_clip
        self.policy_freq = config.td3_policy_freq
        self.gamma = 0.99

        self.total_it = 0
        self._noise_rng = np.random.default_rng(config.random_seeds[0])
        self.replay = ReplayBuffer(config.td3_buffer_size, state_dim, act_dim,
                                   rng=self._noise_rng)

    def _get_state(self, sol: CPRBDSolution = None) -> np.ndarray:
        s = np.zeros(self.s_dim, dtype=np.float32)
        # Per-vehicle normalized position (2 dims)
        s[0:2] = self.net.vehicle_positions[0] / self.cfg.area_size[0]
        # Per-RSU availability mask (R dims)
        s[2:2+self.R] = self.net.available[0]
        # Per-server load (R dims): fraction of MEC CPU capacity used per server
        if sol is not None:
            server_load = np.zeros(self.R)
            for i, (v, a, s_idx) in enumerate(self.net.app_map):
                r = sol.offload_target[i]
                if 0 <= r < self.R:
                    server_load[r] += sol.cpu_freq[i]
            for r in range(self.R):
                s[2+self.R+r] = server_load[r] / max(self.net.F_edge_max[r], 1e6)
        else:
            s[2+self.R:2+2*self.R] = 0.0  # no load info without a solution
        return s

    def _act(self, state: np.ndarray, noise_scale: float = 0.0) -> np.ndarray:
        with torch.no_grad():
            s = torch.from_numpy(state).float().unsqueeze(0)
            a = self.actor(s).squeeze(0).cpu().numpy()
        if noise_scale > 0:
            a += self._noise_rng.normal(0, noise_scale, self.a_dim).astype(np.float32)
        return np.clip(a, -1.0, 1.0)

    def _apply_action(self, action: np.ndarray, rng: np.random.Generator) -> CPRBDSolution:
        sol = CPRBDSolution(self.cfg, self.N)

        # Rescale all action dimensions from tanh [-1,1] to proper ranges
        # Action layout (total dims = 2V + 2VR):
        #   off_bias: action[0:V]           -> [0,1] per vehicle
        #   cpu_bias: action[V:2V]          -> [0,1] per vehicle
        #   P_fracs: action[2V:2V+VR]     -> [0,1] per vehicle-RSU pair, scaled to [0,P_max]
        #   B_fracs: action[2V+VR:2V+2VR] -> [0,1] per vehicle-RSU pair, scaled to [0,B_vehicle_edge/V]
        # Relative indices within each slice:
        #   off_bias[v]       = v
        #   cpu_bias[v]       = v
        #   P_fracs_rel(v,r)  = v*R + r   (0..V*R-1)
        #   B_fracs_rel(v,r)  = v*R + r   (0..V*R-1)

        # offload_bias: [0,1] per vehicle
        off_bias = (action[:self.V] + 1.0) / 2.0
        # cpu_bias: [0,1] per vehicle
        cpu_bias = (action[self.V:2*self.V] + 1.0) / 2.0
        # power fraction: [0,1] per vehicle-RSU pair
        P_fracs = (action[2*self.V:2*self.V+self.V*self.R] + 1.0) / 2.0
        # bandwidth fraction: [0,1] per vehicle-RSU pair
        B_fracs = (action[2*self.V+self.V*self.R:2*self.V+2*self.V*self.R] + 1.0) / 2.0

        for i, (v, a, s) in enumerate(self.net.app_map):
            bias = off_bias[v]
            if bias < 0.33:
                sol.offload_target[i] = -1  # local
                sol.cpu_freq[i] = self.cfg.F_local * cpu_bias[v]
            elif bias < 0.66:
                avail = [r for r in range(self.R) if self.net.available[v, r] > 0]
                if avail:
                    sol.offload_target[i] = int(rng.choice(avail))
                else:
                    sol.offload_target[i] = self.cfg.num_mec_servers
                sol.cpu_freq[i] = self.cfg.F_edge * cpu_bias[v]
            else:
                sol.offload_target[i] = self.cfg.num_mec_servers  # cloud
                sol.cpu_freq[i] = self.cfg.F_cloud * cpu_bias[v]

        for v in range(self.V):
            for r in range(self.R):
                rel_idx = v * self.R + r  # relative index within P_fracs/B_fracs slices
                sol.P_tx[v, r] = P_fracs[rel_idx] * self.cfg.P_max
                sol.B_alloc[v, r] = B_fracs[rel_idx] * self.cfg.B_vehicle_edge / max(self.V, 1)

        self.obj.evaluate(sol)
        return sol

    def _random_solution(self, rng) -> CPRBDSolution:
        sol = CPRBDSolution(self.cfg, self.N)
        sol.random_initialize(self.net, rng)
        self.obj.evaluate(sol)
        return sol

    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        with torch.no_grad():
            for p, tp in zip(source.parameters(), target.parameters()):
                tp.data.mul_(1 - self.tau)
                tp.data.add_(self.tau * p.data)

    def run(self, rng: np.random.Generator) -> CPRBDSolution:
        episode_rewards = []
        best_sol = None
        best_reward = -np.inf
        self.convergence_history = []

        for ep in range(self.cfg.td3_episodes):
            sol = self._random_solution(rng)
            state = self._get_state(sol)
            action = self._act(state, noise_scale=self.policy_noise)

            new_sol = self._apply_action(action, rng)
            reward = -float(new_sol.objectives.sum())
            if new_sol.constraint_violations > 1e-6:
                reward -= 100.0 * new_sol.constraint_violations

            self.replay.add(state.copy(), action.copy(), reward,
                            self._get_state(new_sol).copy())

            if len(self.replay) > self.batch_size:
                self._train_step()

            if reward > best_reward:
                best_reward = reward
                best_sol = new_sol.clone()

            episode_rewards.append(reward)
            if ep % 50 == 0:
                self.convergence_history.append((ep, reward, best_reward))
                print(f"  TD3 ep {ep:3d}: reward={reward:.2e} best={best_reward:.2e}")

        return best_sol if best_sol else sol

    def _train_step(self):
        self.total_it += 1
        batch = self.replay.sample(self.batch_size)

        s_t = torch.from_numpy(batch['s1']).float()
        a_t = torch.from_numpy(batch['a']).float()
        r_t = torch.from_numpy(batch['r']).float().unsqueeze(1)
        s2_t = torch.from_numpy(batch['s2']).float()

        # ---- critic update ----
        with torch.no_grad():
            noise = (torch.randn_like(a_t) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(s2_t) + noise).clamp(-1.0, 1.0)
            q1_target = self.critic1_target(s2_t, next_action)
            q2_target = self.critic2_target(s2_t, next_action)
            q_target = torch.min(q1_target, q2_target)
            y = r_t + self.gamma * q_target

        q1 = self.critic1(s_t, a_t)
        q2 = self.critic2(s_t, a_t)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # ---- delayed actor update ----
        if self.total_it % self.policy_freq == 0:
            actor_loss = -self.critic1(s_t, self.actor(s_t)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            self._soft_update(self.actor_target, self.actor)
            self._soft_update(self.critic1_target, self.critic1)
            self._soft_update(self.critic2_target, self.critic2)
