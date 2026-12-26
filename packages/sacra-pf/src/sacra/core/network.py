"""Network / mobility / contact-window model (paper §III-B).

Vehicles move on a ring road; MEC servers are evenly spaced on the ring.
Contact windows per (vehicle, server) are the maximal contiguous slot
intervals where the vehicle is inside the server's communication range --
these realise constraints Eq.(26a)-(26d).
"""
from dataclasses import dataclass
import numpy as np

from ..config import SystemConfig


@dataclass
class Server:
    sid: int
    name: str
    pos_m: float
    cores: int
    f_core_hz: float
    capacity_hz: float          # cores * f_core (aggregate service rate)


@dataclass
class Vehicle:
    vid: int
    pos0_m: float
    speed_mps: float

    def pos_at(self, t: float, L: float) -> float:
        return (self.pos0_m + self.speed_mps * t) % L


class Network:
    def __init__(self, cfg: SystemConfig, n_vehicles: int, rng,
                 horizon_slots: int, speed_pool=None):
        # speed_pool: optional empirical per-vehicle speeds (m/s)
        # (e.g. the real dataset's mobility.csv).  When provided,
        # vehicle v's speed is speed_pool[v % len] (dataset-paired);
        # otherwise the paper's uniform speed model is used.
        self.cfg = cfg
        self.L = cfg.ring_len_m
        self.horizon_s = horizon_slots * cfg.slot_s
        self.servers = []
        for m in range(cfg.n_servers):
            cores = cfg.mec_core_counts[m % len(cfg.mec_core_counts)]
            self.servers.append(Server(
                sid=m, name=f"MEC-{m}", pos_m=m * self.L / cfg.n_servers,
                cores=cores, f_core_hz=cfg.mec_f_core_hz,
                capacity_hz=cores * cfg.mec_f_core_hz))
        speeds = rng.uniform(*cfg.veh_speed_range, size=n_vehicles)
        if speed_pool is not None:
            sp = np.asarray(speed_pool, dtype=float)
            speeds = np.array([sp[v % len(sp)]
                               for v in range(n_vehicles)])
        dirs = rng.choice([-1.0, 1.0], size=n_vehicles)
        self.vehicles = [Vehicle(v, float(rng.uniform(0, self.L)),
                                 float(speeds[v]) * float(dirs[v]))
                         for v in range(n_vehicles)]
        # contact windows per (vehicle, server): list of (t0, t1) contiguous slots
        self.windows = {}
        for v in self.vehicles:
            for s in self.servers:
                self.windows[(v.vid, s.sid)] = self._windows(v, s)

    # -- geometry -----------------------------------------------------------
    def ring_dist(self, x1: float, x2: float) -> float:
        d = abs(x1 - x2) % self.L
        return min(d, self.L - d)

    def distance(self, vid: int, sid: int, t: float) -> float:
        v = self.vehicles[vid]
        return self.ring_dist(v.pos_at(t, self.L), self.servers[sid].pos_m)

    def gain(self, vid: int, sid: int, t: float) -> float:
        """Normalized channel power gain h = g0 * d^-3 (mean, no fading)."""
        d = max(self.distance(vid, sid, t), 1.0)
        if d > self.cfg.comm_range_m:
            return 0.0
        return self.cfg.path_loss_k / (d ** self.cfg.path_loss_exp)

    def _windows(self, v: Vehicle, s: Server) -> list:
        """Contiguous slot intervals with d <= comm_range (Eq. 26 domains)."""
        step = self.cfg.slot_s
        wins, cur0 = [], None
        n_slots = int(np.ceil(self.horizon_s / step)) + 1
        for k in range(n_slots):
            t = k * step
            inside = self.ring_dist(v.pos_at(t, self.L), s.pos_m) <= self.cfg.comm_range_m
            if inside and cur0 is None:
                cur0 = t
            elif not inside and cur0 is not None:
                wins.append((cur0, t))
                cur0 = None
        if cur0 is not None:
            wins.append((cur0, self.horizon_s))
        return [(a, b) for a, b in wins if b > a]

    def covers(self, vid: int, sid: int, a: float, b: float) -> bool:
        """Eq.(26a)-(26d): some window [w0,w1] with w0 <= a and b <= w1."""
        for w0, w1 in self.windows.get((vid, sid), ()):
            if w0 <= a and b <= w1:
                return True
        return False

    def has_window(self, vid: int, sid: int) -> bool:
        return len(self.windows.get((vid, sid), ())) > 0
