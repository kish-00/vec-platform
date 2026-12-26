"""
baselines.py
============
Benchmark offloading strategies that CP-RBD is compared against.

All baselines share the same Solution/Solution-API as the proposed method, so
they can be plugged into the same simulation loop and metric collectors.

Implemented baselines
---------------------
    Local        - all subtasks executed on the vehicle.
    FullEdge     - all subtasks offloaded to the *single* MEC server with the
                   strongest channel for that vehicle.
    Random       - each subtask independently chooses a feasible execution
                   node (local or any reachable MEC) uniformly at random.
    Greedy       - each subtask offloaded to the *nearest* reachable MEC by
                   Euclidean distance.
    DQN          - a small Deep Q-Network trained online with experience
                   replay. State = (mean C, mean D, N, R, mean channel gain);
                   action = one of R+1 placement classes applied identically to
                   all subtasks in the DAG (coarse but stable). Reward =
                   negative weighted objective. We keep a single shared MLP
                   across all vehicles and train one mini-batch per slot.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import SimConfig
from resource_manager import (
    allocate_resources_continuously,
    compute_makespan,
    estimate_reliability,
)
from task import DAG, MECServer, Solution, Vehicle


# ---------------------------------------------------------------------------
# Reward shaping (shared by DQN and TD3)
# ---------------------------------------------------------------------------
def _rl_reward(sol: Solution, dag: DAG,
               w_energy: float = 0.5, w_delay: float = 0.5,
               w_risk: float = 2.0) -> float:
    """Scalar reward in roughly [-1, 0] used to train both RL baselines.

    Per-DAG makespan and energy are each normalized by the all-local reference
    cost of the same DAG so that (a) the two objectives are on a comparable
    scale and (b) the reward is invariant to fleet size / data-size sweeps.
    The all-local reference is recomputed cheaply from the DAG parameters.

    `sol.deadline_violation` is a probability in [0,1]; penalizing it by
    `w_risk` keeps the signal meaningful without dominating.
    """
    # All-local reference: makespan = sum of compute times; energy = sum kappa*f^2*C
    # (computed from the same closed forms used in resource_manager).
    avg_C = np.mean([st.C for st in dag.subtasks])
    F_v = 2.0  # vehicle CPU, GHz (matches DEFAULT_CONFIG.F_vehicle_GHz)
    ref_delay = avg_C / F_v * 1e-3 * dag.N                 # seconds
    kappa_v = 1.0e-27
    ref_energy = kappa_v * (F_v * 1e9) ** 2 * float(np.sum(
        [st.C * 1e6 for st in dag.subtasks]))              # joules
    ref_delay = max(ref_delay, 1e-6)
    ref_energy = max(ref_energy, 1e-6)
    nd = sol.makespan_mean / ref_delay                     # ~1.0 if all-local
    ne = sol.energy / ref_energy                           # ~1.0 if all-local
    score = w_energy * ne + w_delay * nd + w_risk * sol.deadline_violation
    return -score


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_solution(dag: DAG, x: np.ndarray) -> Solution:
    return Solution(dag=dag, x=x.astype(int),
                    f=np.zeros(dag.N), P=np.zeros(dag.N), B=np.zeros(dag.N),
                    service_times=np.zeros(dag.N),
                    start_times=np.zeros(dag.N),
                    finish_times=np.zeros(dag.N))


def _finalize(sol: Solution, dag: DAG, vehicle: Vehicle,
              mec_servers: List[MECServer], H_v: np.ndarray,
              H_samples: np.ndarray, noise_mw: float, cfg: SimConfig) -> Solution:
    allocate_resources_continuously(sol, dag, vehicle, mec_servers,
                                    H_v, noise_mw, cfg)
    mk = compute_makespan(sol, dag)
    mu, var, vio = estimate_reliability(sol, dag, vehicle, mec_servers,
                                        H_samples, noise_mw, cfg)
    sol.makespan_mean = mu
    sol.makespan_var = var
    sol.deadline_violation = vio
    return sol


# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------
def local_baseline(dags: List[DAG], vehicles: List[Vehicle],
                   mec_servers: List[MECServer],
                   H: np.ndarray, A: np.ndarray,
                   H_samples: np.ndarray, cfg: SimConfig) -> List[Solution]:
    sols = []
    for v, dag in enumerate(dags):
        x = np.zeros(dag.N, dtype=int)
        sol = _make_solution(dag, x)
        sol = _finalize(sol, dag, vehicles[v], mec_servers, H[v],
                        H_samples[:, v, :], cfg.noise_mw, cfg)
        sols.append(sol)
    return sols


# ---------------------------------------------------------------------------
# FullEdge (all subtasks to best-MEC)
# ---------------------------------------------------------------------------
def fulledge_baseline(dags: List[DAG], vehicles: List[Vehicle],
                      mec_servers: List[MECServer],
                      H: np.ndarray, A: np.ndarray,
                      H_samples: np.ndarray, cfg: SimConfig) -> List[Solution]:
    sols = []
    for v, dag in enumerate(dags):
        # Pick the strongest reachable MEC; fall back to local if none reachable
        if A[v].sum() == 0:
            x = np.zeros(dag.N, dtype=int)
        else:
            reachable = np.where(A[v] == 1)[0]
            best_s = reachable[np.argmax(H[v, reachable])] + 1
            x = np.full(dag.N, best_s, dtype=int)
        sol = _make_solution(dag, x)
        sol = _finalize(sol, dag, vehicles[v], mec_servers, H[v],
                        H_samples[:, v, :], cfg.noise_mw, cfg)
        sols.append(sol)
    return sols


# ---------------------------------------------------------------------------
# Random
# ---------------------------------------------------------------------------
def random_baseline(dags: List[DAG], vehicles: List[Vehicle],
                    mec_servers: List[MECServer],
                    H: np.ndarray, A: np.ndarray,
                    H_samples: np.ndarray, cfg: SimConfig,
                    rng: Optional[np.random.Generator] = None) -> List[Solution]:
    if rng is None:
        rng = np.random.default_rng(cfg.seed + 7)
    sols = []
    for v, dag in enumerate(dags):
        reachable = list(np.where(A[v] == 1)[0] + 1)   # MEC ids
        choices = [0] + reachable
        if not reachable:
            choices = [0]
        x = rng.choice(choices, size=dag.N)
        sol = _make_solution(dag, x)
        sol = _finalize(sol, dag, vehicles[v], mec_servers, H[v],
                        H_samples[:, v, :], cfg.noise_mw, cfg)
        sols.append(sol)
    return sols


# ---------------------------------------------------------------------------
# Greedy (nearest RSU)
# ---------------------------------------------------------------------------
def greedy_baseline(dags: List[DAG], vehicles: List[Vehicle],
                    mec_servers: List[MECServer],
                    H: np.ndarray, A: np.ndarray,
                    H_samples: np.ndarray, cfg: SimConfig) -> List[Solution]:
    sols = []
    for v, dag in enumerate(dags):
        if A[v].sum() == 0:
            x = np.zeros(dag.N, dtype=int)
        else:
            reachable = np.where(A[v] == 1)[0]
            # Nearest by distance
            dists = [np.linalg.norm(vehicles[v].pos - mec_servers[s].pos)
                     for s in reachable]
            nearest_s = reachable[int(np.argmin(dists))] + 1
            x = np.full(dag.N, nearest_s, dtype=int)
        sol = _make_solution(dag, x)
        sol = _finalize(sol, dag, vehicles[v], mec_servers, H[v],
                        H_samples[:, v, :], cfg.noise_mw, cfg)
        sols.append(sol)
    return sols


# ---------------------------------------------------------------------------
# Simple DQN baseline
# ---------------------------------------------------------------------------
class _QNetwork:
    """Tiny 2-layer MLP regressor for Q(s, a)."""
    def __init__(self, state_dim: int, n_actions: int,
                 hidden: int = 32, lr: float = 1e-3, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.W1 = self.rng.normal(0, 0.1, (state_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = self.rng.normal(0, 0.1, (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = self.rng.normal(0, 0.1, (hidden, n_actions))
        self.b3 = np.zeros(n_actions)
        self.lr = lr
        self.n_actions = n_actions

    def forward(self, s: np.ndarray) -> np.ndarray:
        s = np.atleast_2d(s)
        h1 = np.tanh(s @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return h2 @ self.W3 + self.b3

    def predict(self, s: np.ndarray) -> int:
        return int(np.argmax(self.forward(s)[0]))

    def train(self, batch: List[Tuple[np.ndarray, int, float, np.ndarray, bool]]):
        # batch: list of (s, a, r, s', done)
        if not batch:
            return
        s = np.array([t[0] for t in batch])
        a = np.array([t[1] for t in batch])
        r = np.array([t[2] for t in batch])
        sp = np.array([t[3] for t in batch])
        done = np.array([t[4] for t in batch]).astype(float)
        q_s = self.forward(s)
        q_sp = self.forward(sp)
        target = q_s.copy()
        idx = np.arange(len(batch))
        target[idx, a] = r + 0.95 * np.max(q_sp, axis=1) * (1 - done)
        # Gradient step (MSE)
        pred = q_s
        err = pred - target              # (B, A)
        # Backprop through tanh layers (simple SGD)
        h1 = np.tanh(s @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        g_out = err / len(batch)         # (B, A)
        grad_W3 = h2.T @ g_out
        grad_b3 = g_out.sum(0)
        g_h2 = g_out @ self.W3.T * (1 - h2 ** 2)
        grad_W2 = h1.T @ g_h2
        grad_b2 = g_h2.sum(0)
        g_h1 = g_h2 @ self.W2.T * (1 - h1 ** 2)
        grad_W1 = s.T @ g_h1
        grad_b1 = g_h1.sum(0)
        self.W3 -= self.lr * grad_W3
        self.b3 -= self.lr * grad_b3
        self.W2 -= self.lr * grad_W2
        self.b2 -= self.lr * grad_b2
        self.W1 -= self.lr * grad_W1
        self.b1 -= self.lr * grad_b1


class DQNAgent:
    """Persistent DQN agent shared across all time slots and runs.

    State features (dim=8):
        [N_subtasks / 20, mean_C / 200, mean_D / 5,
         reachable_count / R, mean_channel_gain,
         mean_F_mec / 30, total_load_norm, deadline_norm]

    Action: index in [0..R]  (0 = all local, k = all to MEC k-1).
    Coarse-grained but stable; CP-RBD's critical-path search is much finer.
    """
    def __init__(self, R: int, seed: int = 0):
        self.R = R
        self.state_dim = 8
        self.n_actions = R + 1
        self.q = _QNetwork(self.state_dim, self.n_actions, seed=seed)
        self.replay = deque(maxlen=2000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.98

    def _state(self, dag: DAG, vehicle: Vehicle,
               mec_servers: List[MECServer],
               A_v: np.ndarray, H_v: np.ndarray,
               total_load_norm: float) -> np.ndarray:
        N = dag.N
        mean_C = float(np.mean([s.C for s in dag.subtasks]))
        mean_D = float(np.mean([s.D_in for s in dag.subtasks]))
        reachable = float(A_v.sum())
        mean_h = float(np.mean(H_v[A_v == 1])) if A_v.sum() > 0 else 0.0
        mean_F = float(np.mean([s.F_max for s in mec_servers]))
        return np.array([
            N / 20.0,
            mean_C / 200.0,
            mean_D / 5.0,
            reachable / max(self.R, 1),
            mean_h * 1e6,           # rescale
            mean_F / 30.0,
            total_load_norm,
            dag.T_max / 10.0,
        ])

    def act(self, dag: DAG, vehicle: Vehicle,
            mec_servers: List[MECServer], A_v: np.ndarray, H_v: np.ndarray,
            total_load_norm: float, explore: bool = True) -> int:
        s = self._state(dag, vehicle, mec_servers, A_v, H_v, total_load_norm)
        if explore and np.random.random() < self.epsilon:
            choices = [0] + [k + 1 for k in range(self.R) if A_v[k] == 1]
            return int(np.random.choice(choices))
        a = self.q.predict(s)
        # Mask unreachable MEC actions
        if a > 0 and A_v[a - 1] == 0:
            choices = [0] + [k + 1 for k in range(self.R) if A_v[k] == 1]
            a = int(np.random.choice(choices))
        return a

    def remember(self, s, a, r, sp, done):
        self.replay.append((s, a, r, sp, done))

    def train_step(self, batch_size: int = 16):
        if len(self.replay) < batch_size:
            return
        idx = np.random.choice(len(self.replay), size=batch_size, replace=False)
        batch = [self.replay[i] for i in idx]
        self.q.train(batch)

    def decay(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# Singleton DQN agent (one per process)
_DQN_AGENT: Optional[DQNAgent] = None


def get_dqn_agent(R: int, seed: int = 0) -> DQNAgent:
    global _DQN_AGENT
    if _DQN_AGENT is None or _DQN_AGENT.R != R:
        _DQN_AGENT = DQNAgent(R, seed=seed)
    return _DQN_AGENT


def reset_dqn_agent(R: int, seed: int = 0) -> DQNAgent:
    global _DQN_AGENT
    _DQN_AGENT = DQNAgent(R, seed=seed)
    return _DQN_AGENT


def dqn_baseline(dags: List[DAG], vehicles: List[Vehicle],
                 mec_servers: List[MECServer],
                 H: np.ndarray, A: np.ndarray,
                 H_samples: np.ndarray, cfg: SimConfig,
                 train: bool = True) -> List[Solution]:
    R = len(mec_servers)
    agent = get_dqn_agent(R, seed=cfg.seed)
    noise_mw = cfg.noise_mw
    sols: List[Solution] = []

    # Compute current load vector (uniform prior)
    load = np.zeros(R)
    cap = np.array([s.F_max for s in mec_servers])

    for v, dag in enumerate(dags):
        total_load_norm = float(np.sum(load / np.maximum(cap, 1e-9)) / max(R, 1))
        a = agent.act(dag, vehicles[v], mec_servers, A[v], H[v],
                      total_load_norm, explore=train)
        # Apply placement: all subtasks to chosen node
        x = np.full(dag.N, a, dtype=int)
        sol = _make_solution(dag, x)
        sol = _finalize(sol, dag, vehicles[v], mec_servers, H[v],
                        H_samples[:, v, :], noise_mw, cfg)
        sols.append(sol)
        # Update load
        for i in range(dag.N):
            if a > 0:
                load[a - 1] += sol.f[i]
        # Reward = negative normalized objective (energy + delay + risk),
        # each scaled so the agent can perceive all objectives.
        r = _rl_reward(sol, dag)
        # Next state (use next vehicle or terminal)
        if v + 1 < len(dags):
            sp = agent._state(dags[v + 1], vehicles[v + 1], mec_servers,
                              A[v + 1], H[v + 1], total_load_norm)
            done = False
        else:
            sp = np.zeros(agent.state_dim)
            done = True
        s = agent._state(dag, vehicles[v], mec_servers, A[v], H[v], total_load_norm)
        agent.remember(s, a, r, sp, done)
        if train:
            agent.train_step(batch_size=16)
    if train:
        agent.decay()
    return sols



# ---------------------------------------------------------------------------
# TD3 Agent (Twin Delayed Deep Deterministic Policy Gradient)
# ---------------------------------------------------------------------------
class _TD3MLP:
    """Reusable multi-layer perceptron with manual forward/backward.

    Used for both Actor (tanh output) and Critic (linear output).
    Small 2-hidden-layer design (64 units) for stable NumPy training.
    """
    def __init__(self, in_dim: int, out_dim: int,
                 hidden: int = 64, out_act: str = "linear", seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.1, (in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.1, (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0, 0.1, (hidden, out_dim))
        self.b3 = np.zeros(out_dim)
        self.out_act = out_act

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass, caches intermediates for backward."""
        self.x = np.atleast_2d(x)
        self.z1 = self.x @ self.W1 + self.b1
        self.h1 = np.tanh(self.z1)
        self.z2 = self.h1 @ self.W2 + self.b2
        self.h2 = np.tanh(self.z2)
        self.z3 = self.h2 @ self.W3 + self.b3
        if self.out_act == "tanh":
            self.out = np.tanh(self.z3)
        else:
            self.out = self.z3
        return self.out

    def backward(self, grad_out: np.ndarray, lr: float) -> None:
        """Backprop through the network and update weights."""
        B = self.x.shape[0]
        if self.out_act == "tanh":
            d3 = grad_out * (1.0 - self.out ** 2)          # (B, out)
        else:
            d3 = grad_out

        grad_W3 = self.h2.T @ d3 / B
        grad_b3 = d3.sum(0) / B
        d2 = d3 @ self.W3.T * (1.0 - self.h2 ** 2)         # (B, hidden)
        grad_W2 = self.h1.T @ d2 / B
        grad_b2 = d2.sum(0) / B
        d1 = d2 @ self.W2.T * (1.0 - self.h1 ** 2)         # (B, hidden)
        grad_W1 = self.x.T @ d1 / B
        grad_b1 = d1.sum(0) / B

        self.W1 -= lr * grad_W1
        self.b1 -= lr * grad_b1
        self.W2 -= lr * grad_W2
        self.b2 -= lr * grad_b2
        self.W3 -= lr * grad_W3
        self.b3 -= lr * grad_b3

    def copy_params_from(self, other: "_TD3MLP") -> None:
        """Hard copy all parameters from another MLP."""
        self.W1[:] = other.W1
        self.b1[:] = other.b1
        self.W2[:] = other.W2
        self.b2[:] = other.b2
        self.W3[:] = other.W3
        self.b3[:] = other.b3

    def polyak_update_from(self, other: "_TD3MLP", tau: float) -> None:
        """Polyak averaging: self = tau * other + (1 - tau) * self."""
        self.W1[:] = tau * other.W1 + (1 - tau) * self.W1
        self.b1[:] = tau * other.b1 + (1 - tau) * self.b1
        self.W2[:] = tau * other.W2 + (1 - tau) * self.W2
        self.b2[:] = tau * other.b2 + (1 - tau) * self.b2
        self.W3[:] = tau * other.W3 + (1 - tau) * self.W3
        self.b3[:] = tau * other.b3 + (1 - tau) * self.b3


class TD3Agent:
    """TD3 agent for vehicular task offloading — NumPy implementation.

    State (8-dim): same normalized features as DQN baseline.
    Action (R+1-dim): continuous scores [−1, 1] for each placement option.
        Final discrete placement = argmax(scores).

    TD3 features:
        Twin Q-networks → reduce overestimation bias.
        Delayed policy updates (every *d* = 2 critic updates).
        Target policy smoothing (Gaussian noise, clipped to ±noise_clip).
        Polyak soft-updates for all target networks.
    """
    def __init__(self, R: int, seed: int = 0):
        self.R = R
        self.state_dim = 8
        self.action_dim = R + 1

        # Actor (policy): state → action scores [−1, 1]
        self.actor = _TD3MLP(self.state_dim, self.action_dim,
                             out_act="tanh", seed=seed)
        self.actor_target = _TD3MLP(self.state_dim, self.action_dim,
                                     out_act="tanh", seed=seed + 1000)
        self.actor_target.copy_params_from(self.actor)

        # Twin Critics: (state, action) → Q-value
        critic_in = self.state_dim + self.action_dim
        self.critic1 = _TD3MLP(critic_in, 1, out_act="linear", seed=seed + 2000)
        self.critic2 = _TD3MLP(critic_in, 1, out_act="linear", seed=seed + 3000)
        self.critic1_target = _TD3MLP(critic_in, 1, out_act="linear", seed=seed + 4000)
        self.critic2_target = _TD3MLP(critic_in, 1, out_act="linear", seed=seed + 5000)
        self.critic1_target.copy_params_from(self.critic1)
        self.critic2_target.copy_params_from(self.critic2)

        # Replay buffer
        self.replay = deque(maxlen=50000)

        # Hyperparameters
        self.gamma = 0.95
        self.tau = 0.005
        self.policy_noise = 0.1
        self.noise_clip = 0.2
        self.policy_delay = 2
        self.actor_lr = 1e-2     # plain-SGD actor rate (no Adam here)
        self.critic_lr = 3e-3
        self._total_steps = 0
        self.exploration_noise = 0.15
        self.noise_decay = 0.995
        self.noise_min = 0.02

    def _state(self, dag: DAG, vehicle: Vehicle,
               mec_servers: List[MECServer],
               A_v: np.ndarray, H_v: np.ndarray,
               total_load_norm: float) -> np.ndarray:
        """Same 8-dim normalised state vector as the DQN baseline."""
        N = dag.N
        mean_C = float(np.mean([s.C for s in dag.subtasks]))
        mean_D = float(np.mean([s.D_in for s in dag.subtasks]))
        reachable = float(A_v.sum())
        mean_h = float(np.mean(H_v[A_v == 1])) if A_v.sum() > 0 else 0.0
        mean_F = float(np.mean([s.F_max for s in mec_servers]))
        return np.array([
            N / 20.0,
            mean_C / 200.0,
            mean_D / 5.0,
            reachable / max(self.R, 1),
            mean_h * 1e6,
            mean_F / 30.0,
            total_load_norm,
            dag.T_max / 10.0,
        ])

    def act(self, dag: DAG, vehicle: Vehicle,
            mec_servers: List[MECServer], A_v: np.ndarray, H_v: np.ndarray,
            total_load_norm: float, explore: bool = True) -> int:
        """Return discrete placement (0 = local, k = MEC k−1)."""
        s = self._state(dag, vehicle, mec_servers, A_v, H_v, total_load_norm)
        scores = self.actor.forward(s)[0].copy()
        if explore:
            scores += np.random.normal(0, self.exploration_noise,
                                       size=self.action_dim)
        # Mask unreachable MECs
        for k in range(self.R):
            if A_v[k] == 0:
                scores[k + 1] = -100.0
        return int(np.argmax(scores))

    def remember(self, s: np.ndarray, a: int, r: float,
                 sp: np.ndarray, done: bool) -> None:
        self.replay.append((s, a, r, sp, done))

    def train_step(self, batch_size: int = 64) -> None:
        """One training step: update critics (every call), actor (every `policy_delay`)."""
        self._total_steps += 1
        if len(self.replay) < batch_size:
            return

        # ---- sample batch ----
        idx = np.random.choice(len(self.replay), size=batch_size, replace=False)
        batch = [self.replay[i] for i in idx]
        s = np.array([t[0] for t in batch])                                     # (B, S)
        a_int = np.array([t[1] for t in batch], dtype=int)                      # (B,)
        r = np.array([t[2] for t in batch])                                     # (B,)
        sp = np.array([t[3] for t in batch])                                    # (B, S)
        done = np.array([t[4] for t in batch]).astype(float)                    # (B,)

        # one-hot encoded action for critic input
        a_vec = np.zeros((batch_size, self.action_dim))                         # (B, A)
        a_vec[np.arange(batch_size), a_int] = 1.0

        # ---- target actions with smoothing ----
        ap = self.actor_target.forward(sp)                                       # (B, A)
        noise = np.random.normal(0, self.policy_noise, size=ap.shape)
        noise = np.clip(noise, -self.noise_clip, self.noise_clip)
        ap = np.clip(ap + noise, -1.0, 1.0)

        # ---- target Q (min of twin critics) ----
        sa_target = np.concatenate([sp, ap], axis=1)                             # (B, S+A)
        q1_target = self.critic1_target.forward(sa_target)[:, 0]                 # (B,)
        q2_target = self.critic2_target.forward(sa_target)[:, 0]                 # (B,)
        q_target = np.minimum(q1_target, q2_target)
        y = r + self.gamma * q_target * (1.0 - done)                            # (B,)

        # ---- update critic 1 ----
        sa = np.concatenate([s, a_vec], axis=1)                                  # (B, S+A)
        q1 = self.critic1.forward(sa)[:, 0]                                      # (B,)
        err1 = 2.0 * (q1 - y) / batch_size                                       # (B,)
        self.critic1.backward(err1[:, None], self.critic_lr)

        # ---- update critic 2 ----
        q2 = self.critic2.forward(sa)[:, 0]                                      # (B,)
        err2 = 2.0 * (q2 - y) / batch_size                                       # (B,)
        self.critic2.backward(err2[:, None], self.critic_lr)

        # ---- delayed policy update ----
        # Every `policy_delay` critic updates, run one deterministic-policy-
        # gradient step on the actor: maximize Q1(s, actor(s)). The gradient is
        # back-propagated through critic1 (held frozen) into the actor output,
        # as implemented in `_actor_gradient` / `_update_actor` below.
        if self._total_steps % self.policy_delay == 0:
            self._update_actor(batch_size)

        # Soft-update targets
        self.actor_target.polyak_update_from(self.actor, self.tau)
        self.critic1_target.polyak_update_from(self.critic1, self.tau)
        self.critic2_target.polyak_update_from(self.critic2, self.tau)


    def _actor_gradient(self, s: np.ndarray, a_pred: np.ndarray) -> np.ndarray:
        """Compute gradient of −Q1(s, a_pred) w.r.t. a_pred via backprop through critic1.

        Returns d_loss/d_a_pred shape (B, A).
        
        Uses the cached intermediate values from the most recent
        critic1.forward() call, which must have been made with
        input = np.concatenate([s, a_pred], axis=1).
        """
        B = s.shape[0]
        A = self.action_dim
        S = self.state_dim

        # critic1.forward(sa) cached:
        #   h1 = tanh(sa @ W1 + b1),  h2 = tanh(h1 @ W2 + b2),  z3 = h2 @ W3 + b3
        # We want dQ1/d(sa_input), then extract the action columns.

        # Gradient of loss = −Q1 w.r.t. z3.  We return the *per-sample* sum of
        # d_loss/d_a; the actor's backward() already divides by B, so this is
        # the correct mean gradient when consumed by actor.backward().
        d_z3 = -np.ones((B, 1))

        # Backprop through critic1 (read from cached fields)
        d_h2 = d_z3 * self.critic1.W3.T                                        # (B, hidden)
        # self.critic1.h2 = tanh(self.critic1.z2)
        d_z2 = d_h2 * (1.0 - self.critic1.h2 ** 2)
        d_h1 = d_z2 @ self.critic1.W2.T
        d_z1 = d_h1 * (1.0 - self.critic1.h1 ** 2)
        d_sa = d_z1 @ self.critic1.W1.T                                         # (B, S+A)

        # Extract gradient w.r.t. action part (last A columns)
        d_a = d_sa[:, S:]                                                       # (B, A)
        return d_a

    def _update_actor(self, batch_size: int) -> None:
        """Update actor using deterministic policy gradient through critic1."""
        # Sample a batch for the actor update (fresh sample to decouple from critic update)
        idx = np.random.choice(len(self.replay), size=batch_size, replace=False)
        batch = [self.replay[i] for i in idx]
        s = np.array([t[0] for t in batch])

        # Forward through actor
        a_pred = self.actor.forward(s)                                          # (B, A)

        # Forward through critic1 (caches intermediates for gradient computation)
        sa = np.concatenate([s, a_pred], axis=1)
        _ = self.critic1.forward(sa)                                             # (B, 1)

        # Gradient of −Q1 w.r.t. a_pred
        d_a = self._actor_gradient(s, a_pred)

        # Backward through actor
        self.actor.backward(d_a, self.actor_lr)


# Singleton TD3 agent (one per process)
_TD3_AGENT: Optional[TD3Agent] = None


def get_td3_agent(R: int, seed: int = 0) -> TD3Agent:
    global _TD3_AGENT
    if _TD3_AGENT is None or _TD3_AGENT.R != R:
        _TD3_AGENT = TD3Agent(R, seed=seed)
    return _TD3_AGENT


def reset_td3_agent(R: int, seed: int = 0) -> TD3Agent:
    global _TD3_AGENT
    _TD3_AGENT = TD3Agent(R, seed=seed)
    return _TD3_AGENT


def td3_baseline(dags: List[DAG], vehicles: List[Vehicle],
                 mec_servers: List[MECServer],
                 H: np.ndarray, A: np.ndarray,
                 H_samples: np.ndarray, cfg: SimConfig,
                 train: bool = True) -> List[Solution]:
    """TD3-based offloading baseline.

    Uses a TD3 agent that outputs continuous scores per placement option.
    The placement with highest score (after argmax) is applied to all subtasks
    in the DAG, matching the DQN baseline's action interface for fair comparison.
    """
    R = len(mec_servers)
    agent = get_td3_agent(R, seed=cfg.seed)
    noise_mw = cfg.noise_mw
    sols: List[Solution] = []

    load = np.zeros(R)
    cap = np.array([s.F_max for s in mec_servers])

    for v, dag in enumerate(dags):
        total_load_norm = float(np.sum(load / np.maximum(cap, 1e-9)) / max(R, 1))
        a = agent.act(dag, vehicles[v], mec_servers, A[v], H[v],
                      total_load_norm, explore=train)
        x = np.full(dag.N, a, dtype=int)
        sol = _make_solution(dag, x)
        sol = _finalize(sol, dag, vehicles[v], mec_servers, H[v],
                        H_samples[:, v, :], noise_mw, cfg)
        sols.append(sol)
        for i in range(dag.N):
            if a > 0:
                load[a - 1] += sol.f[i]

        r = _rl_reward(sol, dag)
        if v + 1 < len(dags):
            sp = agent._state(dags[v + 1], vehicles[v + 1], mec_servers,
                              A[v + 1], H[v + 1], total_load_norm)
            done = False
        else:
            sp = np.zeros(agent.state_dim)
            done = True
        s = agent._state(dag, vehicles[v], mec_servers, A[v], H[v], total_load_norm)
        agent.remember(s, a, r, sp, done)
        if train:
            agent.train_step(batch_size=64)

    if train:
        agent.exploration_noise = max(agent.noise_min,
                                      agent.exploration_noise * agent.noise_decay)
    return sols


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
BASELINE_FUNCS = {
    "Local":    local_baseline,
    "FullEdge": fulledge_baseline,
    "Random":   random_baseline,
    "Greedy":   greedy_baseline,
    "DQN":      dqn_baseline,
    "TD3":      td3_baseline,
}
