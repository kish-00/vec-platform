"""System configuration for VEC CO-SC."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class VECSystemConfig:
    """VEC system configuration matching reference paper Table 3."""

    # Network topology
    num_vehicles: int = 20            # V
    num_mec_servers: int = 6          # R
    num_services: int = 8             # K
    max_storage_per_server: int = 3   # services cached per ES
    num_time_slots: int = 10          # T

    # Computation capabilities (GHz)
    F_local: float = 2.0
    F_edge: float = 20.0
    F_cloud: float = 200.0

    # Communication (Hz)
    B_vehicle_edge: float = 100e6     # 100 Mbps
    B_edge_cloud: float = 1e9         # 1 Gbps

    # Energy model
    kappa: float = 1e-26              # computing energy efficiency coefficient

    # Task parameters
    task_data_range: tuple = (50e3, 300e3)         # 50-300 KB (bits)
    cpu_cycles_per_bit_range: tuple = (10e6, 200e6) # cycles/bit
    max_task_delay: float = 400e-3                  # 400 ms

    # Service data
    service_data_size: float = 5e6     # 5 MB per service

    # Reliability (chance-constraint)
    beta_safety: float = 2.0           # safety factor
    epsilon_reliability: float = 0.05  # Pr(T > Tmax) <= epsilon

    # Wireless channel
    sigma2: float = 1e-9               # white Gaussian noise power (W)
    P_max: float = 1.0                 # max transmission power (W)
    path_loss_exp: float = 3.0         # path loss exponent
    path_loss_const: float = 1e-3      # path loss constant (reference gain at 1m)

    # Vehicle mobility
    area_size: tuple = (1000.0, 1000.0)  # meters (X_max, Y_max)
    vehicle_speed_range: tuple = (10.0, 30.0)  # m/s
    rsu_positions: list = field(default_factory=lambda: [
        (200.0, 200.0), (500.0, 200.0), (800.0, 200.0),
        (200.0, 500.0), (500.0, 500.0), (800.0, 500.0),
    ])
    rsu_coverage: float = 300.0        # meters

    # Random seed
    seed: int = 42

    def __post_init__(self) -> None:
        assert self.num_mec_servers == len(self.rsu_positions), \
            "rsu_positions must match num_mec_servers"

    def as_array(self) -> dict:
        return {
            "F_local_GHz": self.F_local,
            "F_edge_GHz": self.F_edge,
            "F_cloud_GHz": self.F_cloud,
            "B_vehicle_edge_MHz": self.B_vehicle_edge / 1e6,
            "B_edge_cloud_GHz": self.B_edge_cloud / 1e9,
            "P_max_W": self.P_max,
            "T_max_ms": self.max_task_delay * 1e3,
        }
