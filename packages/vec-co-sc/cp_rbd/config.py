"""Simulation configuration for CP-RBD framework."""
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class RBDSimulationConfig:
    # ------------------ Network Topology ------------------
    num_vehicles: int = 10
    num_mec_servers: int = 4
    area_size: Tuple[float, float] = (1000.0, 1000.0)
    rsu_positions: List[Tuple[float, float]] = field(default_factory=lambda: [
        (200, 200), (500, 200), (800, 200), (500, 500),
    ])
    rsu_coverage: float = 250.0          # meters

    # ------------------ Vehicle ------------------
    vehicle_speed_range: Tuple[float, float] = (10.0, 30.0)   # m/s
    F_local: float = 1.0                  # local CPU GHz

    # ------------------ MEC Server ------------------
    F_edge: float = 5.0                   # per-core GHz
    cores_per_server: int = 8
    F_cloud: float = 50.0                 # cloud CPU GHz
    max_storage_per_server: int = 3       # max cached services

    # ------------------ DAG Tasks ------------------
    # rng.integers high bound is exclusive; code adds +1 at call sites
    # so num_apps_per_vehicle=(1,3) gives 1–3 apps and subtasks_per_app=(4,12) gives 4–12 subtasks
    num_apps_per_vehicle: Tuple[int, int] = (1, 3)
    subtasks_per_app: Tuple[int, int] = (4, 12)
    subtask_workload_range: Tuple[float, float] = (0.5, 5.0)  # Giga-cycles
    subtask_data_range: Tuple[float, float] = (0.5, 10.0)     # MB
    dag_density: float = 0.4              # edge probability in DAG (0-1)

    # ------------------ Deadlines ------------------
    deadline_factor: float = 2.0          # deadline = factor × min_possible_time

    # ------------------ Wireless ------------------
    P_max: float = 2.0                    # max tx power (W)
    B_vehicle_edge: float = 20e6          # Hz per vehicle-RSU link
    sigma2: float = 1e-9                  # noise power
    path_loss_exp: float = 3.0
    path_loss_const: float = 1e-3
    bitrate_backhaul: float = 10e9        # backhaul wired rate (bit/s), ~10 Gbps

    # ------------------ Reliability (Eq 29) ------------------
    beta_safety: float = 2.0              # safety factor for mean-variance bound
    channel_cv: float = 0.15              # channel coefficient of variation for σ estimation

    # ------------------ CP-RBD Parameters ------------------
    cp_risk_threshold: float = 0.15       # risk threshold for critical-path tasks
    population_size: int = 100
    max_iterations: int = 200

    # ------------------ TD3 Parameters ------------------
    td3_learning_rate: float = 3e-4
    td3_buffer_size: int = 100000
    td3_batch_size: int = 256
    td3_tau: float = 0.005
    td3_policy_noise: float = 0.2
    td3_noise_clip: float = 0.5
    td3_policy_freq: int = 2
    td3_episodes: int = 200

    # ------------------ Experiment ------------------
    random_seeds: List[int] = field(default_factory=lambda: [42, 123, 256, 512, 1024])
    num_runs_per_seed: int = 1

    @property
    def max_subtasks(self) -> int:
        return self.subtasks_per_app[1]

    def validate(self):
        assert len(self.rsu_positions) == self.num_mec_servers, \
            f"rsu_positions ({len(self.rsu_positions)}) != num_mec_servers ({self.num_mec_servers})"
        assert self.num_vehicles > 0
        assert self.num_mec_servers > 0
