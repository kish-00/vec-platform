"""
environment.py
==============
Simulates the vehicular network environment.

  * Vehicles move on a Manhattan grid (roads every ``block_size_m`` meters).
  * MEC servers (RSUs) are placed at fixed street intersections.
  * Channel gain follows log-distance path loss + log-normal shadowing.
  * A per-slot connectivity matrix ``a[v, s]`` is computed (1 if vehicle v can
    reach MEC server s).

The environment is deterministic given a seed; calling ``step()`` advances
mobility and refreshes the channel realizations.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from config import (NOISE_PSD_MW_PER_MHZ, PATH_LOSS_EXPONENT, REFERENCE_DISTANCE_M,
                    REFERENCE_PATHLOSS_DB, SHADOWING_STD_DB, SimConfig)
from task import MECServer, Vehicle


class Environment:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = cfg.rng(offset=1000)
        self.vehicles: List[Vehicle] = []
        self.mec_servers: List[MECServer] = []
        self.t: int = 0
        self._init_network()

    # ------------------------------------------------------------------ init
    def _init_network(self) -> None:
        cfg = self.cfg
        # Place MEC servers at regularly spaced intersections
        nx = int(np.sqrt(cfg.R))
        ny = int(np.ceil(cfg.R / nx))
        xs = np.linspace(cfg.block_size_m, cfg.area_width_m - cfg.block_size_m, nx)
        ys = np.linspace(cfg.block_size_m, cfg.area_height_m - cfg.block_size_m, ny)
        sid = 0
        for ix in range(nx):
            for iy in range(ny):
                if sid >= cfg.R:
                    break
                # Random MEC capacity in [F_min, F_max]
                F_cap = self.rng.uniform(cfg.F_mec_GHz_min, cfg.F_mec_GHz_max)
                self.mec_servers.append(
                    MECServer(sid=sid,
                              pos=np.array([xs[ix], ys[iy]]),
                              F_max=F_cap,
                              B_max=cfg.B_mec_MHz))
                sid += 1
        # Fallback: if R not a perfect square, fill remaining along the diagonal
        while sid < cfg.R:
            F_cap = self.rng.uniform(cfg.F_mec_GHz_min, cfg.F_mec_GHz_max)
            x = self.rng.uniform(0, cfg.area_width_m)
            y = self.rng.uniform(0, cfg.area_height_m)
            self.mec_servers.append(
                MECServer(sid=sid, pos=np.array([x, y]),
                          F_max=F_cap, B_max=cfg.B_mec_MHz))
            sid += 1

        # Spawn vehicles on roads (x or y aligned to grid lines)
        for vid in range(cfg.V):
            # Snap to nearest road line
            if self.rng.random() < 0.5:
                x = self.rng.choice(np.arange(0, cfg.area_width_m + 1, cfg.block_size_m))
                y = self.rng.uniform(0, cfg.area_height_m)
                heading = 0.0 if self.rng.random() < 0.5 else np.pi
            else:
                x = self.rng.uniform(0, cfg.area_width_m)
                y = self.rng.choice(np.arange(0, cfg.area_height_m + 1, cfg.block_size_m))
                heading = np.pi / 2 if self.rng.random() < 0.5 else -np.pi / 2

            speed_kmh = self.rng.uniform(cfg.v_min_kmh, cfg.v_max_kmh)
            speed_ms = speed_kmh * 1000.0 / 3600.0
            self.vehicles.append(
                Vehicle(vid=vid,
                        pos=np.array([x, y]),
                        speed=speed_ms,
                        heading=heading,
                        F_v=cfg.F_vehicle_GHz,
                        P_max=cfg.P_vehicle_max_mW))

    # ------------------------------------------------------------------ step
    def step(self) -> None:
        """Advance one time slot: move vehicles and refresh shadowing."""
        cfg = self.cfg
        for v in self.vehicles:
            # Occasionally re-choose heading (intersection turns)
            if self.rng.random() < 0.1:
                v.heading = self.rng.choice([0, np.pi / 2, np.pi, -np.pi / 2])
            v.move(cfg.dt_s, (cfg.area_width_m, cfg.area_height_m))
        self.t += 1

    # ----------------------------------------------------------- connectivity
    def connectivity_matrix(self) -> np.ndarray:
        """Return (V, R) binary connectivity matrix."""
        V = len(self.vehicles)
        R = len(self.mec_servers)
        A = np.zeros((V, R), dtype=np.int8)
        for v in self.vehicles:
            for s in self.mec_servers:
                d = np.linalg.norm(v.pos - s.pos)
                if d <= self.cfg.connectivity_radius_m:
                    A[v.vid, s.sid] = 1
        return A

    # --------------------------------------------------------------- channels
    def channel_gains(self) -> np.ndarray:
        """Return (V, R) channel gain matrix (linear scale, h = PL_lin * fading)."""
        V = len(self.vehicles)
        R = len(self.mec_servers)
        H = np.zeros((V, R))
        for v in self.vehicles:
            for s in self.mec_servers:
                d = max(np.linalg.norm(v.pos - s.pos), REFERENCE_DISTANCE_M)
                # Path loss in dB
                pl_db = (REFERENCE_PATHLOSS_DB
                         + 10 * PATH_LOSS_EXPONENT
                         * np.log10(d / REFERENCE_DISTANCE_M))
                # Log-normal shadowing
                shadow = self.rng.normal(0, SHADOWING_STD_DB)
                pl_db += shadow
                # Linear gain (treat h as power gain)
                H[v.vid, s.sid] = 10.0 ** (-pl_db / 10.0)
        return H

    def sample_channel_gains(self, n_samples: int) -> np.ndarray:
        """Return (n_samples, V, R) channel realizations for Monte-Carlo reliability."""
        V = len(self.vehicles)
        R = len(self.mec_servers)
        samples = np.zeros((n_samples, V, R))
        # Distance-based deterministic component computed once
        dist = np.zeros((V, R))
        for v in self.vehicles:
            for s in self.mec_servers:
                d = max(np.linalg.norm(v.pos - s.pos),
                        REFERENCE_DISTANCE_M)
                dist[v.vid, s.sid] = d
        pl_db_det = (REFERENCE_PATHLOSS_DB
                     + 10 * PATH_LOSS_EXPONENT
                     * np.log10(dist / REFERENCE_DISTANCE_M))
        for k in range(n_samples):
            shadow = self.rng.normal(0, SHADOWING_STD_DB,
                                     size=(V, R))
            pl_db = pl_db_det + shadow
            samples[k] = 10.0 ** (-pl_db / 10.0)
        return samples

    # --------------------------------------------------------------- snapshot
    def snapshot(self) -> Dict:
        return {
            "t": self.t,
            "vehicles": [{"vid": v.vid, "pos": v.pos.tolist(),
                          "speed": v.speed, "heading": v.heading}
                         for v in self.vehicles],
            "mec_servers": [{"sid": s.sid, "pos": s.pos.tolist(),
                             "F_max": s.F_max, "B_max": s.B_max}
                            for s in self.mec_servers],
        }
