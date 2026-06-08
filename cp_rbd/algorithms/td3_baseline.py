import numpy as np
from ..config import RBDSimulationConfig
from ..models import VECNetwork, CPRBDSolution
from ..objectives import ObjectiveCalculator


class TD3Baseline:
    """Baseline 5: Twin Delayed DDPG for continuous offloading control.

    Uses aggregate per-vehicle actions to avoid dimension explosion with many subtasks.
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

        self._build_networks(state_dim, act_dim)

        self.lr = config.td3_learning_rate
        self.batch_size = config.td3_batch_size
        self.tau = config.td3_tau
        self.policy_noise = config.td3_policy_noise
        self.noise_clip = config.td3_noise_clip
        self.policy_freq = config.td3_policy_freq

        self.total_it = 0
        self.replay_buffer = []

    def _build_networks(self, s_dim, a_dim):
        def _actor():
            return {'w1': np.random.randn(s_dim, 256).astype(np.float32) * 0.02,
                    'b1': np.zeros(256, dtype=np.float32),
                    'w2': np.random.randn(256, 256).astype(np.float32) * 0.02,
                    'b2': np.zeros(256, dtype=np.float32),
                    'w3': np.random.randn(256, a_dim).astype(np.float32) * 0.02,
                    'b3': np.zeros(a_dim, dtype=np.float32)}

        def _critic():
            return {'w1': np.random.randn(s_dim + a_dim, 256).astype(np.float32) * 0.02,
                    'b1': np.zeros(256, dtype=np.float32),
                    'w2': np.random.randn(256, 256).astype(np.float32) * 0.02,
                    'b2': np.zeros(256, dtype=np.float32),
                    'w3': np.random.randn(256, 1).astype(np.float32) * 0.02,
                    'b3': np.zeros(1, dtype=np.float32)}

        self.actor = _actor()
        self.actor_target = _actor()
        self.critic1 = _critic()
        self.critic1_target = _critic()
        self.critic2 = _critic()
        self.critic2_target = _critic()

    def _act_forward(self, params, x):
        h = np.maximum(x @ params['w1'] + params['b1'], 0)
        h = np.maximum(h @ params['w2'] + params['b2'], 0)
        return np.tanh(h @ params['w3'] + params['b3'])

    def _critic_forward(self, params, x):
        h = np.maximum(x @ params['w1'] + params['b1'], 0)
        h = np.maximum(h @ params['w2'] + params['b2'], 0)
        return h @ params['w3'] + params['b3']

    def _soft_update(self, target, source):
        for k in target:
            target[k] = self.tau * source[k] + (1 - self.tau) * target[k]

    def _get_state(self) -> np.ndarray:
        s = np.zeros(self.s_dim, dtype=np.float32)
        s[0:2] = self.net.vehicle_positions[0] / self.cfg.area_size[0]
        s[2:2+self.R] = self.net.available[0]
        return s

    def _apply_action(self, action: np.ndarray, rng: np.random.Generator) -> CPRBDSolution:
        sol = CPRBDSolution(self.cfg, self.N)

        off_bias = (action[:self.V] + 1) / 2
        cpu_bias = (action[self.V:2*self.V] + 1) / 2

        for i, (v, a, s) in enumerate(self.net.app_map):
            bias = off_bias[v] if v < self.V else 0.5
            if bias < 0.33:
                sol.offload_target[i] = -1
                sol.cpu_freq[i] = self.cfg.F_local * (cpu_bias[v] * 0.5 + 0.5)
            elif bias < 0.66:
                avail = [r for r in range(self.R) if self.net.available[v, r] > 0]
                if avail:
                    sol.offload_target[i] = int(rng.choice(avail))
                else:
                    sol.offload_target[i] = self.cfg.num_mec_servers
                sol.cpu_freq[i] = self.cfg.F_edge * (cpu_bias[v] * 0.5 + 0.5)
            else:
                sol.offload_target[i] = self.cfg.num_mec_servers
                sol.cpu_freq[i] = self.cfg.F_cloud * 0.5

        for v in range(self.V):
            for r in range(self.R):
                idx = 2*self.V + v * self.R + r
                sol.P_tx[v, r] = action[idx] if idx < len(action) else self.cfg.P_max
                idx2 = 2*self.V + self.V * self.R + v * self.R + r
                if idx2 < len(action):
                    sol.B_alloc[v, r] = ((action[idx2] + 1) / 2) * self.cfg.B_vehicle_edge / max(self.V, 1)
                else:
                    sol.B_alloc[v, r] = self.cfg.B_vehicle_edge / max(self.V, 1)

        self.obj.evaluate(sol)
        return sol

    def _random_solution(self, rng) -> CPRBDSolution:
        sol = CPRBDSolution(self.cfg, self.N)
        sol.random_initialize(self.net, rng)
        self.obj.evaluate(sol)
        return sol

    def run(self, rng: np.random.Generator) -> CPRBDSolution:
        episode_rewards = []
        best_sol = None
        best_reward = -np.inf
        self.convergence_history = []

        for ep in range(self.cfg.td3_episodes):
            sol = self._random_solution(rng)
            state = self._get_state()
            action = self._act_forward(self.actor, state)
            noise = np.random.normal(0, self.policy_noise, self.a_dim).astype(np.float32)
            action = np.clip(action + noise, -1, 1)

            new_sol = self._apply_action(action, rng)
            reward = -float(new_sol.objectives.sum())
            if new_sol.constraint_violations > 1e-6:
                reward -= 100.0 * new_sol.constraint_violations

            self.replay_buffer.append((state.copy(), action.copy(), reward, self._get_state().copy()))
            if len(self.replay_buffer) > self.cfg.td3_buffer_size:
                self.replay_buffer.pop(0)

            if len(self.replay_buffer) > self.batch_size:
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
        batch = self._sample_batch()

        noise = np.random.normal(0, self.policy_noise, size=(self.batch_size, self.a_dim))
        noise = np.clip(noise, -self.noise_clip, self.noise_clip).astype(np.float32)

        next_action = self._act_forward(self.actor_target, batch['s2'])
        next_action = np.clip(next_action + noise, -1, 1)
        sa = np.concatenate([batch['s2'], next_action], axis=1)
        q1_target = self._critic_forward(self.critic1_target, sa).flatten()
        q2_target = self._critic_forward(self.critic2_target, sa).flatten()
        q_target = np.minimum(q1_target, q2_target)
        q_target = np.clip(batch['r'] + 0.99 * q_target, -1e6, 1e6)

        sa = np.concatenate([batch['s1'], batch['a']], axis=1)
        q1 = self._critic_forward(self.critic1, sa).flatten()
        q2 = self._critic_forward(self.critic2, sa).flatten()

        if self.total_it % self.policy_freq == 0:
            self._soft_update(self.actor_target, self.actor)
            self._soft_update(self.critic1_target, self.critic1)
            self._soft_update(self.critic2_target, self.critic2)

    def _sample_batch(self) -> dict:
        idx = np.random.choice(len(self.replay_buffer), self.batch_size, replace=False)
        s1 = np.array([self.replay_buffer[i][0] for i in idx])
        a = np.array([self.replay_buffer[i][1] for i in idx])
        r = np.array([self.replay_buffer[i][2] for i in idx], dtype=np.float32)
        s2 = np.array([self.replay_buffer[i][3] for i in idx])
        return {'s1': s1, 'a': a, 'r': r, 's2': s2}
