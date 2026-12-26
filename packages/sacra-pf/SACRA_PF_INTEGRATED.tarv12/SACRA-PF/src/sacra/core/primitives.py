"""Wireless link, compute and energy primitives (paper §III-C, §III-D).

Equation/code map:
  Eq.(5)   uplink Shannon rate  r = W log2(1 + P h / (N0 W))
  Eq.(7)   compute duration     tau_k = c_k / f_k
  Eq.(15)  DVFS dynamic energy  E^dyn = kappa f^2 c
  Eq.(16)  local CPU energy aggregate (sum of Eq. 15 over local tasks)
  Eq.(17)  transmission energy  E^tx = P_tx * t_tx   (rx analogous)
  Eq.(18)  total vehicle-accounted energy (16) + (17) terms on the route
  Eq.(20)  battery account with safe reserve: B_usable = B_cap (1 - rho)
"""
import math
import numpy as np

from ..config import SystemConfig


# ---------------------------------------------------------------- Eq. (5) ---
def uplink_rate(gain: float, cfg: SystemConfig) -> float:
    """Shannon capacity [bps] for the vehicle->server link at mean gain h."""
    if gain <= 0.0:
        return 0.0
    snr = cfg.tx_power_w * gain / cfg.noise_power_w
    return cfg.bandwidth_hz * math.log2(1.0 + snr)


def realised_rate(gain: float, cfg: SystemConfig, rng) -> float:
    """Realised rate under Rayleigh block fading: h~ = h * xi, xi ~ Exp(1)."""
    xi = float(rng.exponential(1.0))
    r = uplink_rate(gain * xi, cfg)
    return max(r, cfg.min_rate_bps)


def tx_time(bits: float, rate_bps: float) -> float:
    if bits <= 0.0:
        return 0.0
    return bits / max(rate_bps, 1.0)


# ---------------------------------------------------------------- Eq. (7) ---
def compute_duration(cycles: float, f_hz: float) -> float:
    return cycles / f_hz


def local_speed(critical: bool, cfg: SystemConfig) -> float:
    """DVFS speed assignment on the vehicle CPU (Eq. 16-18 instantiation):
    critical-path tasks run at f_hi, others at f_lo."""
    return cfg.veh_f_hi_hz if critical else cfg.veh_f_lo_hz


# ------------------------------------------------------- Eq. (15)-(18) ------
def e_dyn(cycles: float, f_hz: float, cfg: SystemConfig) -> float:
    """DVFS dynamic energy of one task: kappa f^2 c (Eq. 15)."""
    return cfg.kappa * f_hz * f_hz * cycles


def e_tx(seconds: float, cfg: SystemConfig) -> float:
    """Transmission energy (Eq. 17): P_tx * t."""
    return cfg.tx_power_w * seconds


def e_rx(seconds: float, cfg: SystemConfig) -> float:
    """Downlink receive energy on the vehicle side (Eq. 17 analogue)."""
    return cfg.rx_power_w * seconds


# ---------------------------------------------------------------- Eq. (20) --
def battery_usable(cfg: SystemConfig) -> float:
    """Safe-reserve battery budget available for admission decisions."""
    return cfg.battery_usable_j
