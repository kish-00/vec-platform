"""Two-timescale resource control (paper §VI, Eq. 39-40 and Eq. 60).

UNITS (dimensionally coherent by construction): every quantity in this
controller is expressed in CYCLES PER SLOW WINDOW, where one slow window
lasts  cfg.slow_period * slot_s  seconds (default 8 slots x 1 s = 8 s):

  F_win[m]  = capacity_hz[m] * window_s        executable cycles in one
                                               slow window on server m
  R_m       reservation, initialised at the operating-point prior
            tt_init_frac * F_win[m] (bootstrap; fixed before the episode
            starts, uses no per-arrival information)
  D_m       a candidate route's total demand on server m (cycles)

Slow timescale (Eq. 60): causal per-server reservations updated by EMA over
the cycles OBSERVED EXECUTED in the last slow window (no future information):
    R_m <- clip((1 - eta) R_m + eta * L_m(window), 0, F_win[m])
fired every cfg.slow_period decision slots (horizon_slots / slow_period
times per episode -- 3 windows per 24-slot episode by default).

Fast timescale (Eq. 39-40): per-arrival supplementary provisioning. A route
placing D_m cycles on server m is provisionable iff
    D_m <= R_m + S_max_m,   S_max_m = supp_frac * F_win[m]
and the actually leased supplementary amount is
    S_m = max(0, D_m - R_m),  cost = price * S_m        (Eq. 39-40).

Ablation "no-two-timescale" bypasses the gate (static provisioning).
"""
import numpy as np


class TwoTimescaleController:
    def __init__(self, servers, cfg):
        self.cfg = cfg
        self.window_s = cfg.slow_period * cfg.slot_s        # slow window [s]
        # window capacity: executable cycles per slow window (same unit as
        # a workflow's server demand D_m and as the reservation R_m)
        self.F = {s.sid: s.capacity_hz * self.window_s for s in servers}
        self.reservation = {m: cfg.tt_init_frac * Fm
                            for m, Fm in self.F.items()}
        self.lease_cost = 0.0
        self.leases = []

    # -------------------------------------------------------- Eq. (60) -----
    def slow_update(self, observed_window_cycles: dict):
        """EMA reservation update from the last slow window (causal).

        observed_window_cycles: cycles executed on each server WITHIN the
        closing window (same unit as the reservation)."""
        eta = self.cfg.tt_ema_eta
        for m, Fm in self.F.items():
            Lm = float(observed_window_cycles.get(m, 0.0))
            self.reservation[m] = float(np.clip(
                (1.0 - eta) * self.reservation[m] + eta * Lm, 0.0, Fm))

    # ---------------------------------------------------- Eq. (39)-(40) ----
    def gate_ok(self, m: int, demand_cycles: float) -> bool:
        """Pure feasibility gate: one route's demand within the window's
        reservation + supplementary cap (all in cycles per slow window)."""
        S_max = self.cfg.tt_supp_frac * self.F[m]
        return demand_cycles <= self.reservation[m] + S_max

    def provision(self, m: int, demand_cycles: float) -> float:
        """Lease accounting for the CHOSEN route only. Returns lease cycles."""
        lease = max(0.0, demand_cycles - self.reservation[m])
        self.lease_cost += self.cfg.tt_price * lease
        self.leases.append(lease)
        return lease
