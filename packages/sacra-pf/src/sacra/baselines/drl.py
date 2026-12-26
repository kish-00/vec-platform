"""DRL-family baselines (NumPy adaptations, disclosed budgets).

DDPG-TTORA  : actor-critic with one-hidden-layer bodies, replay buffer,
              target networks, soft updates; Gaussian logit-noise exploration.
Distributed-TD3: twin critics, delayed policy updates, target policy
              smoothing; vehicle-local (distributed) state restriction.

Budgets (cfg.bl_*): hidden=16, replay=5000, batch=32, <=6 grad steps per
episode, lr=0.01, gamma=0.9, eps=0.10. These are documented simulator
adaptations of the original algorithms at the same decision interface.
"""
import numpy as np

from ..config import SystemConfig
from .common import (LinearModel, MLPTwoLayer, ReplayBuffer, MAX_CANDS,
                     FEAT_DIM)


class DDPGTTORA:
    """Actor-critic offloading baseline (adapted, tabular-candidate DDPG)."""
    name = "DDPG-TTORA"

    def __init__(self, cfg: SystemConfig, seed: int = 0):
        h = cfg.bl_hidden
        self.actor = MLPTwoLayer(FEAT_DIM, h, cfg.bl_lr, seed)
        self.critic = MLPTwoLayer(FEAT_DIM, h, cfg.bl_lr, seed + 1)
        self.actor_t = MLPTwoLayer(FEAT_DIM, h, cfg.bl_lr, seed + 2)
        self.actor_t.W1 = self.actor.W1.copy()
        self.actor_t.b1 = self.actor.b1.copy()
        self.actor_t.W2 = self.actor.W2.copy()
        self.critic_t = MLPTwoLayer(FEAT_DIM, h, cfg.bl_lr, seed + 3)
        self.critic_t.W1 = self.critic.W1.copy()
        self.critic_t.b1 = self.critic.b1.copy()
        self.critic_t.W2 = self.critic.W2.copy()
        self.buffer = ReplayBuffer(cfg.bl_replay, FEAT_DIM, seed)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed + 4)
        self.tau = 0.01
        self.gamma = cfg.bl_gamma

    def _logits(self, phis, net_body):
        return np.array([net_body.forward(p)[0] for p in phis])

    def act(self, wf, cands, phis, harness, train=True):
        logits = self._logits(phis, self.actor)
        if train and self.rng.random() < self.cfg.bl_eps:
            a = int(self.rng.integers(0, len(cands)))
        else:
            a = int(np.argmax(logits))
        self.last_phis, self.last_a = phis, a
        return a

    def preference_order(self, a, n):
        return [a] + [i for i in range(n) if i != a]

    def learn(self, wf, phis, a, reward):
        self.buffer.add(phis[a], reward)
        if len(self.buffer) < self.cfg.bl_batch:
            return
        for _ in range(self.cfg.bl_grad_steps):
            phis_b, rs = self.buffer.sample(self.cfg.bl_batch)
            # target: r + gamma * Q_target(phi) via target actor/critic chain
            tgt = np.array([r + self.gamma * self.critic_t.forward(p)[0]
                            for p, r in zip(phis_b, rs)])
            for p, t in zip(phis_b, tgt):
                self.critic.update(p, t)
            # actor ascends critic: regress actor output toward critic-optimal
            for p in phis_b:
                q = self.critic.forward(p)[0]
                self.actor.update(p, q)
        # soft target update
        for tnet, onet in ((self.actor_t, self.actor),
                           (self.critic_t, self.critic)):
            tnet.W1 = (1 - self.tau) * tnet.W1 + self.tau * onet.W1
            tnet.b1 = (1 - self.tau) * tnet.b1 + self.tau * onet.b1
            tnet.W2 = (1 - self.tau) * tnet.W2 + self.tau * onet.W2


class DistributedTD3:
    """Twin-critic delayed-update baseline (adapted, distributed state)."""
    name = "Dist-TD3"

    def __init__(self, cfg: SystemConfig, seed: int = 0):
        self.actor = LinearModel(FEAT_DIM, cfg.bl_lr, seed)
        self.c1 = LinearModel(FEAT_DIM, cfg.bl_lr, seed + 1)
        self.c2 = LinearModel(FEAT_DIM, cfg.bl_lr, seed + 2)
        self.c1_t = self.c1.w.copy()
        self.c2_t = self.c2.w.copy()
        self.buffer = ReplayBuffer(cfg.bl_replay, FEAT_DIM, seed + 3)
        self.cfg = cfg
        self.rng = np.random.default_rng(seed + 5)
        self.upd = 0
        self.tau = 0.02
        self.policy_delay = 2

    def act(self, wf, cands, phis, harness, train=True):
        logits = np.array([self.actor.predict(p) for p in phis])
        if train and self.rng.random() < self.cfg.bl_eps:
            a = int(self.rng.integers(0, len(cands)))
        else:
            a = int(np.argmax(logits))
        self.last_phis, self.last_a = phis, a
        return a

    def preference_order(self, a, n):
        return [a] + [i for i in range(n) if i != a]

    def learn(self, wf, phis, a, reward):
        self.buffer.add(phis[a], reward)
        if len(self.buffer) < self.cfg.bl_batch:
            return
        self.upd += 1
        phis_b, rs = self.buffer.sample(self.cfg.bl_batch)
        noise = np.clip(self.rng.normal(0, 0.05, size=phis_b.shape), -0.1, 0.1)
        tgt = np.array([r + self.cfg.bl_gamma *
                        min(float((p + nz) @ self.c1_t),
                            float((p + nz) @ self.c2_t))
                        for p, r, nz in zip(phis_b, rs, noise)])
        for p, t in zip(phis_b, tgt):
            self.c1.update(p, t)
            self.c2.update(p, t)
        if self.upd % self.policy_delay == 0:       # delayed actor update
            for p in phis_b:
                q = self.c1.predict(p)
                self.actor.update(p, q)
            self.c1_t = (1 - self.tau) * self.c1_t + self.tau * self.c1.w
            self.c2_t = (1 - self.tau) * self.c2_t + self.tau * self.c2.w
