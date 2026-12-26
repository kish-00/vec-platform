"""Learning-based baselines: REGAIL, DOMDRL, MORL-TBER (NumPy adaptations).

REGAIL  : expert-guided offloading -- behaviour cloning on a min-delay expert
          for the first `bc_steps` decisions, then linear-Q fine-tuning with
          the expert-augmented replay (imitation-then-RL protocol, disclosed).
DOMDRL  : distributed multi-objective DRL adaptation -- per-decision random
          scalarisation weight w ~ U(0.2, 0.8), linear Q over candidate
          features, vehicle-local (decentralised) information pattern.
MORL-TBER : multi-objective RL with threshold-based energy routing -- if the
          minimum analytic energy estimate exceeds an adaptive threshold,
          route locally; otherwise Chebyshev-style pick among non-handover
          candidates; thresholds adapted by online regret updates.
"""
import numpy as np

from ..config import SystemConfig
from ..core.topology import KIND_LOCAL, KIND_MEC, KIND_HAND
from .common import FEAT_DIM, analytic_est


class REGAIL:
    name = "REGAIL"

    def __init__(self, cfg: SystemConfig, seed: int = 0):
        self.cfg = cfg
        self.w = np.zeros(FEAT_DIM)          # Q head (argmin form: score)
        self.rng = np.random.default_rng(seed)
        self.bc_steps = 200
        self.n_seen = 0
        self.lr = cfg.bl_lr

    def _expert(self, wf, cands, phis, harness):
        best, bi = None, 0
        for i, c in enumerate(cands):
            t_est, _ = analytic_est(wf, c, harness.net, self.cfg, 0.0)
            if best is None or t_est < best:
                best, bi = t_est, i
        return bi

    def act(self, wf, cands, phis, harness, train=True):
        if train and self.n_seen < self.bc_steps:
            self.n_seen += 1
            return self._expert(wf, cands, phis, harness)
        self.n_seen += 1
        scores = np.array([p @ self.w for p in phis])
        if train and self.rng.random() < self.cfg.bl_eps:
            return int(self.rng.integers(0, len(cands)))
        return int(np.argmin(scores))

    def preference_order(self, a, n):
        return [a] + [i for i in range(n) if i != a]

    def learn(self, wf, phis, a, reward):
        # Q-style update on the taken action's features toward -|reward|
        phi = phis[a]
        target = -abs(reward)                # lower score = better
        err = target - float(phi @ self.w)
        self.w += self.lr * err * phi


class DOMDRL:
    name = "DOMDRL"

    def __init__(self, cfg: SystemConfig, seed: int = 0):
        self.cfg = cfg
        self.w = np.zeros(FEAT_DIM)
        self.rng = np.random.default_rng(seed)
        self.lr = cfg.bl_lr
        self.w_hint = 0.5

    def act(self, wf, cands, phis, harness, train=True):
        if train:
            self.w_hint = float(self.rng.uniform(0.2, 0.8))   # random preference
        scores = np.array([self.w_hint * p[1] + (1 - self.w_hint) * p[2]
                           + 0.1 * (p @ self.w) for p in phis])
        if train and self.rng.random() < self.cfg.bl_eps:
            return int(self.rng.integers(0, len(cands)))
        return int(np.argmin(scores))

    def preference_order(self, a, n):
        return [a] + [i for i in range(n) if i != a]

    def learn(self, wf, phis, a, reward):
        phi = phis[a]
        err = -abs(reward) - float(phi @ self.w)
        self.w += self.lr * err * phi


class MORLTBER:
    name = "MORL-TBER"

    def __init__(self, cfg: SystemConfig, seed: int = 0):
        self.cfg = cfg
        self.theta_E = 0.35 * cfg.battery_usable_j   # energy threshold
        self.w_hint = 0.5
        self.lr = cfg.bl_lr
        self.rng = np.random.default_rng(seed)

    def act(self, wf, cands, phis, harness, train=True):
        e_ests = [p[2] * self.cfg.battery_usable_j for p in phis]
        i_local = next((i for i, c in enumerate(cands)
                        if c.kind == KIND_LOCAL), 0)
        if min(e_ests) > self.theta_E:
            return i_local                        # threshold-based energy routing
        best, bi = None, i_local
        for i, c in enumerate(cands):
            if c.kind == KIND_HAND:
                continue
            v = self.w_hint * phis[i][1] + (1 - self.w_hint) * phis[i][2]
            if best is None or v < best:
                best, bi = v, i
        return bi

    def preference_order(self, a, n):
        return [a] + [i for i in range(n) if i != a]

    def learn(self, wf, phis, a, reward):
        # regret adaptation: energy overuse tightens the threshold, misses
        # loosen it; delay regret shifts the delay/energy weight
        if reward < 0:
            self.theta_E *= 1.05
        else:
            self.theta_E *= 0.98
        self.theta_E = float(np.clip(self.theta_E,
                                     0.1 * self.cfg.battery_usable_j,
                                     2.0 * self.cfg.battery_usable_j))
        self.w_hint = float(np.clip(self.w_hint + self.lr * np.sign(reward)
                                    * 0.05, 0.05, 0.95))
