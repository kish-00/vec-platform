"""SACRA-PF system configuration.

All physical parameters in one place. Equation references map to the client's
paper; every constant used by an equation is documented next to that equation's
implementation in the sacra.core modules.
"""
from dataclasses import dataclass, field
import numpy as np

GLOBAL_SEED = 20260927


@dataclass(frozen=True)
class SystemConfig:
    # ---- episode / time ---------------------------------------------------
    slot_s: float = 1.0               # discrete decision slot length [s]
    horizon_slots: int = 24           # episode horizon (slots)
    slow_period: int = 8              # slow timescale interval (slots) for Eq.(60)

    # ---- wireless uplink (Eq. 5) ------------------------------------------
    bandwidth_hz: float = 1.0e6       # W  per-vehicle uplink bandwidth [Hz]
    noise_psd_w_per_hz: float = 3.9811e-21   # N0 = -174 dBm/Hz in W/Hz
    tx_power_w: float = 0.5           # P_tx 27 dBm
    rx_power_w: float = 0.1           # P_rx downlink receive power (vehicle side)
    path_loss_k: float = 1.0e-4       # g0 normalized path-loss gain constant
    path_loss_exp: float = 3.0        # path-loss exponent
    comm_range_m: float = 600.0       # V2I connectivity range (contact windows)
    min_rate_bps: float = 5.0e4       # rate floor under deep fade (realised replay)

    # ---- compute (Eq. 7, 15-18) --------------------------------------------
    kappa: float = 1.0e-28            # DVFS effective capacitance (E = kappa f^2 c)
    veh_f_hi_hz: float = 0.9e9        # vehicle CPU high speed (critical-path tasks)
    veh_f_lo_hz: float = 0.6e9        # vehicle CPU low speed (non-critical tasks)
    mec_f_core_hz: float = 2.2e9      # MEC core rated speed (fixed per Eq.16-18 note)
    mec_core_counts: tuple = (3, 4, 5, 4, 3)   # per server
    backhaul_bps: float = 5.0e7       # inter-server backhaul (Eq. 11 context)

    # ---- mobility / topology ------------------------------------------------
    ring_len_m: float = 2000.0        # ring road length
    n_servers: int = 5
    veh_speed_range: tuple = (8.0, 20.0)   # m/s

    # ---- handover (Eq. 13, 25) ---------------------------------------------
    ho_signal_s: float = 0.10         # HO signalling delay (Eq. 13)
    mig_bits: float = 2.0e5 * 8       # session state migration size (Eq. 25)

    # ---- workload ------------------------------------------------------------
    dag_min_tasks: int = 6
    dag_max_tasks: int = 8
    ref_speed_hz: float = 1.2e9       # reference speed for deadline sizing
    deadline_slack_range: tuple = (0.9, 1.3)

    # ---- battery (Eq. 20) ------------------------------------------------------
    battery_j: float = 4.0            # effective per-episode energy budget
    reserve_frac: float = 0.15        # safe reserve fraction rho

    # ---- arrival process --------------------------------------------------------
    arrival_rate_per_veh: float = 0.05   # workflows / vehicle / second

    # ---- conformal calibration (Eq. 48-56) -------------------------------------
    alpha: float = 0.025              # miscoverage -> 97.5% joint target
    n_min_context: int = 50           # min pilot samples to support a context
    s_min_time: float = 0.02          # scale floors keep scales positive (Eq. 48)
    s_min_energy: float = 0.005
    pilot_episodes: int = 4
    pilot_max_episodes: int = 12   # Algorithm 2: pilot extends until
                                   # Eq. 56 context support (n_min) is
                                   # met, capped here for bounded runtime
    val_episodes: int = 2
    test_episodes: int = 6
    weight_grid: tuple = (0.3, 0.5, 0.7)   # Algorithm 2 operating-point grid

    # ---- two-timescale control (Eq. 39-40, 60) ----------------------------------
    tt_ema_eta: float = 0.35          # reservation smoothing (Eq. 60)
    tt_init_frac: float = 0.70        # initial reservation prior, frac of capacity
    tt_supp_frac: float = 0.60        # supplementary lease cap, frac of capacity (39-40)
    tt_price: float = 1.0e-9          # cost per supplementary cycle

    # ---- learner budgets (baselines; disclosed adaptations) ----------------------
    bl_hidden: int = 16
    bl_replay: int = 5000
    bl_batch: int = 32
    bl_grad_steps: int = 6
    bl_lr: float = 0.01
    bl_gamma: float = 0.9
    bl_eps: float = 0.10

    @property
    def battery_usable_j(self) -> float:
        return self.battery_j * (1.0 - self.reserve_frac)   # Eq. (20)

    @property
    def noise_power_w(self) -> float:
        return self.noise_psd_w_per_hz * self.bandwidth_hz


DEFAULT = SystemConfig()
