"""
config.py
=========
Central configuration for the Scenario-Adaptive Predictive Many-Objective DAG
Resource Optimization Framework for Energy-Efficient Autonomous Vehicular
Networks.

All tunable simulation parameters live here so the rest of the codebase is
kept clean and reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Physical & network constants
# ---------------------------------------------------------------------------
NOISE_POWER_DBM       = -100.0          # N0 in dBm per MHz (noise PSD)
NOISE_PSD_MW_PER_MHZ  = 10.0 ** ((NOISE_POWER_DBM - 30.0) / 10.0)   # mW/MHz
PATH_LOSS_EXPONENT     = 3.5
SHADOWING_STD_DB       = 6.0
REFERENCE_DISTANCE_M   = 1.0            # d0 in path-loss model
REFERENCE_PATHLOSS_DB  = 38.0           # PL(d0) in dB at 1m, ~2.4 GHz carrier
CARRIER_FREQ_GHZ       = 2.4
LIGHT_SPEED            = 3.0e8

# Minimum uplink rate floor (Mb/s) to prevent numerical blow-up at cell edge
MIN_RATE_MBPS          = 0.5

# Switched-capacitance coefficients (energy/cycle ~ kappa * f^2)
# Vehicle ECU: small package, hot environment -> less efficient
KAPPA_VEHICLE          = 1.0e-27        # vehicle local compute
# MEC server: data-center grade silicon, lower Vdd -> more efficient
KAPPA_MEC              = 1.0e-29        # MEC server (per-cycle cheaper)

# ---------------------------------------------------------------------------
# Default simulation parameters (publication-grade baseline)
# ---------------------------------------------------------------------------
@dataclass
class SimConfig:
    # ---- Topology ----
    V: int = 40                              # number of vehicles
    R: int = 10                              # number of MEC servers (RSUs)
    area_width_m: float = 600.0             # Manhattan grid extent (m)
    area_height_m: float = 600.0
    block_size_m: float = 100.0              # city block size
    road_width_m: float = 20.0

    # ---- Mobility ----
    v_min_kmh: float = 20.0
    v_max_kmh: float = 60.0
    dt_s: float = 1.0                        # time slot length

    # ---- Compute capacities ----
    F_vehicle_GHz: float = 2.0               # per-vehicle CPU (in-vehicle ECU)
    F_mec_GHz_min: float = 30.0              # MEC capacity sampled in this range
    F_mec_GHz_max: float = 80.0
    kappa_vehicle: float = KAPPA_VEHICLE
    kappa_mec: float = KAPPA_MEC

    # ---- Communication ----
    B_mec_MHz: float = 20.0                  # per-vehicle-MEC-link bandwidth pool
    P_vehicle_max_mW: float = 250.0          # ~24 dBm max transmit power
    connectivity_radius_m: float = 300.0     # RSU coverage radius
    # Interference model: 'ofdma' assumes orthogonal per-vehicle RBs (I_v,s = 0),
    # consistent with Eq. (4) where I_v,s appears but is zero under orthogonal
    # scheduling. 'full' computes co-channel interference from other vehicles
    # transmitting to the same MEC on shared spectrum (I_v,s = Σ_{u≠v} P_{u,s}*h_{u,s}).
    interference_model: str = 'ofdma'

    # ---- DAG generation ----
    N_subtasks: int = 10                     # subtasks per application
    dag_fatness: float = 0.5
    dag_density: float = 0.5
    dag_ccr: float = 1.0                     # communication-to-computation ratio
    C_min_Mc: float = 50.0                   # CPU cycles, Mcycles
    C_max_Mc: float = 200.0
    D_min_Mbits: float = 0.5                 # input data size, Mbits
    D_max_Mbits: float = 5.0
    out_data_ratio: float = 0.2              # output/input data ratio

    # ---- Reliability ----
    beta_safety: float = 1.645               # 95% one-sided Gaussian quantile
    T_max_s: float = 0.3                     # DAG deadline lower floor (s)
    # Tightness of the per-DAG deadline relative to its all-local critical path:
    # T_max = deadline_factor * local_critical_path_makespan.
    # factor < 1 forces offloading (local cannot meet it); ~1.0 is tight-but-fair.
    deadline_factor: float = 1.0
    n_channel_samples: int = 8               # reliability Monte-Carlo samples

    # ---- CP-RBD ----
    max_iterations: int = 10
    no_improve_patience: int = 5
    # epsilon-constraint Pareto grid: (lo, hi, n_points) as fractions of the
    # unconstrained baseline objective. A denser grid yields a richer front.
    pareto_grid_E: Tuple[float, float, int] = (0.5, 2.0, 6)   # eta_E scaling
    pareto_grid_B: Tuple[float, float, int] = (0.3, 1.6, 6)   # eta_B scaling

    # ---- Simulation horizon ----
    T_slots: int = 20
    n_runs: int = 3
    seed: int = 42

    # ---- Scenario sweeps (publication-grade) ----
    V_sweep: Tuple[int, ...] = (20, 40, 60, 80, 100)
    R_sweep: Tuple[int, ...] = (5, 10, 15, 20)
    N_sweep: Tuple[int, ...] = (5, 10, 15, 20)
    D_sweep: Tuple[float, ...] = (0.5, 2.0, 3.5, 5.0)   # max data size sweep

    @property
    def noise_mw(self) -> float:
        # Backward-compat: total noise in 1 MHz band (used as PSD)
        return NOISE_PSD_MW_PER_MHZ

    def rng(self, offset: int = 0) -> np.random.Generator:
        return np.random.default_rng(self.seed + offset)

    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items()}


# Module-level default config for convenience
DEFAULT_CONFIG = SimConfig()


# ---------------------------------------------------------------------------
# Algorithm labels (kept consistent across all baselines & plotting)
# ---------------------------------------------------------------------------
ALGORITHMS: List[str] = [
    "Local",          # all subtasks local
    "FullEdge",       # all subtasks to nearest MEC
    "Random",         # random feasible assignment
    "Greedy",         # nearest-RSU heuristic
    "DQN",            # simple Deep Q-Network baseline
    "TD3",            # Twin Delayed DDPG baseline
    "CP-RBD",         # proposed method
]

# Distinct, color-blind-safe palette for 7 methods
ALGORITHM_COLORS: Dict[str, str] = {
    "Local":    "#d62728",
    "FullEdge": "#ff7f0e",
    "Random":   "#bcbd22",
    "Greedy":   "#9467bd",
    "DQN":      "#17becf",
    "TD3":      "#2ca02c",
    "CP-RBD":   "#1f77b4",
}

ALGORITHM_MARKERS: Dict[str, str] = {
    "Local":    "o",
    "FullEdge": "s",
    "Random":   "v",
    "Greedy":   "D",
    "DQN":      "P",
    "TD3":      "^",
    "CP-RBD":   "*",
}
