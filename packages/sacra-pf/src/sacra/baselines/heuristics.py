"""Heuristic baselines: CoTOP, EMOTO, robust two-timescale (adaptations).

CoTOP : cooperative task offloading & partitioning -- enumerates barrier cuts,
        picks the cut minimising the analytic makespan estimate, served by the
        least-loaded window-feasible server. No learning (protocol: heuristic).
EMOTO : energy-minimal multi-objective task offloading -- min-max normalised
        objective pick max(T_norm, E_norm) over window-feasible candidates.
Robust-TTS : robust two-timescale allocation -- Lyapunov drift-plus-penalty
        with per-vehicle delay-debt and energy-debt queues:
            min_a  w T_a + lambda E_a + V (Q_v T_a + Z_v E_a)   (analytic)
        V = 10, lambda = 0.5; debts updated from realised outcomes.
"""
import numpy as np

from ..config import SystemConfig
from ..core.topology import KIND_LOCAL
from .common import analytic_est


class CoTOP:
    name = "CoTOP"

    def __init__(self, cfg: SystemConfig, seed: int = 0):
        self.cfg = cfg

    def act(self, wf, cands, phis, harness, train=True):
        best, bi = None, 0
        for i, c in enumerate(cands):
            t_est, _ = analytic_est(wf, c, harness.net, self.cfg,
                                    harness._load_frac(c.m) if c.m >= 0 else 0.0)
            if c.m >= 0:
                t_est += 0.5 * harness._load_frac(c.m)     # load-aware
            if best is None or t_est < best:
                best, bi = t_est, i
        return bi

    def preference_order(self, a, n):
        return [a] + [i for i in range(n) if i != a]

    def learn(self, wf, phis, a, reward):
        pass


class EMOTO:
    name = "EMOTO"

    def __init__(self, cfg: SystemConfig, seed: int = 0):
        self.cfg = cfg

    def act(self, wf, cands, phis, harness, train=True):
        best, bi = None, 0
        for i, p in enumerate(phis):
            v = max(p[1], p[2])                    # min-max normalised
            if best is None or v < best:
                best, bi = v, i
        return bi

    def preference_order(self, a, n):
        return [a] + [i for i in range(n) if i != a]

    def learn(self, wf, phis, a, reward):
        pass


class RobustTTS:
    name = "Robust-TTS"

    def __init__(self, cfg: SystemConfig, seed: int = 0):
        self.cfg = cfg
        self.V = 10.0
        self.lam = 0.5
        self.Q = {}          # vid -> delay debt (EMA of positive deadline excess)
        self.Z = {}          # vid -> energy debt (EMA of energy above usable/2)

    def act(self, wf, cands, phis, harness, train=True):
        Qv = self.Q.get(wf.vehicle_id, 0.0)
        Zv = self.Z.get(wf.vehicle_id, 0.0)
        best, bi = None, 0
        for i, p in enumerate(phis):
            t_n, e_n = p[1], p[2]
            v = (self.w_hint() * t_n + self.lam * e_n
                 + self.V * (Qv * t_n + Zv * e_n))
            if best is None or v < best:
                best, bi = v, i
        return bi

    def w_hint(self):
        return 0.5

    def preference_order(self, a, n):
        return [a] + [i for i in range(n) if i != a]

    def learn(self, wf, phis, a, reward):
        # debts from the realised reward direction (no labels needed):
        # negative reward implies deadline or energy stress -> raise debts
        q = self.Q.get(wf.vehicle_id, 0.0)
        z = self.Z.get(wf.vehicle_id, 0.0)
        stress = max(0.0, -reward)
        self.Q[wf.vehicle_id] = 0.8 * q + 0.2 * stress
        self.Z[wf.vehicle_id] = 0.8 * z + 0.2 * max(0.0, stress - 0.5)
