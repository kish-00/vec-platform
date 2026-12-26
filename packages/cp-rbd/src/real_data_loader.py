"""
real_data_loader.py
===================
Adapter that ingests the user-provided real-world datasets into the CP-RBD
framework's Vehicle / MECServer / DAG data structures.

Inputs
------
* AVN_tasks_dataset_500_vehicles.csv
    - 2000 task rows, 489 unique vehicles, ~4 tasks/vehicle
    - Columns: TaskID, VehicleID, PositionX, PositionY, TaskType,
               ServiceTime_ms, DataRate_Mbps, ArrivalTime_sec,
               ServiceTime_sec, TaskSize_Mb, PowerTransmission_kW
    - Position area: 0..2000 m  x  0..100 m  (a vehicular corridor)

* ev_traffic_data_100000_vehicles_.xlsx
    - 100,000 vehicle rows
    - Columns: VehicleType, Speed, EnergyConsumption, PowerTransmission,
               DataRate, Delay, Bandwidth, Throughput, ChannelCapacity,
               SoC, TrafficDataType
    - Used to assign each AVN vehicle a realistic speed / bandwidth / SoC
      by joining on TrafficDataType and randomly pairing.

Mapping
-------
* Vehicle.pos            <- (PositionX, PositionY) from AVN CSV
* Vehicle.speed          <- Speed (m/s) sampled from EV XLSX
* Vehicle.F_v            <- SimConfig.F_vehicle_GHz (default 2.0 GHz)
* Vehicle.P_max          <- SimConfig.P_vehicle_max_mW (default 250 mW,
                            a realistic V2X transmit power; the user's
                            PowerTransmission_kW column appears to be a
                            charging/propulsion power, not RF power)
* MECServer.pos          <- evenly spaced along the 2000 m corridor
* Subtask.C              <- ServiceTime_sec * F_v * 1000   (Mcycles)
* Subtask.D_in           <- TaskSize_Mb                    (Mbits)
* Subtask.D_out          <- TaskSize_Mb * 0.2
* DAG.T_max              <- 1.5 * sum(ServiceTime_sec)    (loose deadline)
* DAG edges              <- chain tasks of the same vehicle in arrival order
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import SimConfig
from task import DAG, MECServer, Subtask, Vehicle


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_avn_tasks(csv_path: str) -> pd.DataFrame:
    """Load the AVN tasks dataset, sorted by (VehicleID, ArrivalTime_sec)."""
    df = pd.read_csv(csv_path)
    df = df.sort_values(["VehicleID", "ArrivalTime_sec"]).reset_index(drop=True)
    return df


def load_ev_traffic(xlsx_path: str, n_rows: int = None) -> pd.DataFrame:
    """Load the EV traffic dataset (optionally a sample)."""
    df = pd.read_excel(xlsx_path, sheet_name="in", nrows=n_rows)
    return df


# ---------------------------------------------------------------------------
# Vehicle fleet builder
# ---------------------------------------------------------------------------
def build_real_vehicles(avn_df: pd.DataFrame,
                        ev_df: pd.DataFrame,
                        cfg: SimConfig,
                        n_vehicles: int = None,
                        seed: int = 42) -> List[Vehicle]:
    """Build Vehicle objects from the AVN + EV datasets.

    Parameters
    ----------
    avn_df : AVN tasks DataFrame
    ev_df  : EV traffic DataFrame (used for Speed / SoC sampling)
    cfg    : SimConfig (for F_v, P_max defaults)
    n_vehicles : if None, use all unique vehicles in AVN df; else first N
    seed   : RNG seed for reproducible EV pairing
    """
    rng = np.random.default_rng(seed)

    # Group AVN rows by vehicle, take the first row per vehicle to get position
    veh_rows = (avn_df.groupby("VehicleID", as_index=False)
                       .first()
                       .sort_values("VehicleID")
                       .reset_index(drop=True))
    if n_vehicles is not None and n_vehicles < len(veh_rows):
        veh_rows = veh_rows.iloc[:n_vehicles].reset_index(drop=True)

    # Re-index VehicleID to 0..V-1 (so it indexes into env.vehicles cleanly)
    veh_rows["vid"] = np.arange(len(veh_rows))

    # Sample one EV traffic row per AVN vehicle to give it a speed
    ev_speeds = ev_df["Speed"].to_numpy()
    sampled_speed_idx = rng.integers(0, len(ev_speeds), size=len(veh_rows))
    veh_rows["speed_ms"] = ev_speeds[sampled_speed_idx]

    # Direction (heading): along the corridor (x-axis). Half east, half west.
    headings = np.where(rng.random(len(veh_rows)) < 0.5, 0.0, np.pi)

    vehicles: List[Vehicle] = []
    for _, r in veh_rows.iterrows():
        vehicles.append(Vehicle(
            vid=int(r["vid"]),
            pos=np.array([float(r["PositionX"]), float(r["PositionY"])]),
            speed=float(r["speed_ms"]),
            heading=float(headings[r["vid"]]),
            F_v=cfg.F_vehicle_GHz,
            P_max=cfg.P_vehicle_max_mW,
        ))

    return vehicles


def build_real_mec_servers(cfg: SimConfig,
                           area_width_m: float = 2000.0,
                           area_height_m: float = 100.0
                           ) -> List[MECServer]:
    """Place R MEC servers evenly along the vehicular corridor."""
    R = cfg.R
    rng = np.random.default_rng(cfg.seed + 7)
    xs = np.linspace(area_width_m * 0.05,
                     area_width_m * 0.95,
                     R)
    servers: List[MECServer] = []
    for sid, x in enumerate(xs):
        F_cap = rng.uniform(cfg.F_mec_GHz_min, cfg.F_mec_GHz_max)
        servers.append(MECServer(
            sid=sid,
            pos=np.array([float(x), area_height_m * 0.5]),
            F_max=F_cap,
            B_max=cfg.B_mec_MHz,
        ))
    return servers


# ---------------------------------------------------------------------------
# DAG builder (one DAG per vehicle per slot, built from real tasks)
# ---------------------------------------------------------------------------
def build_real_dags_for_fleet(avn_df: pd.DataFrame,
                              vehicles: List[Vehicle],
                              cfg: SimConfig,
                              slot: int = 0,
                              n_subtasks_target: int = None
                              ) -> List[DAG]:
    """Build one DAG per vehicle from the AVN tasks dataset.

    Each vehicle's tasks are chained in arrival order:
        task_0 -> task_1 -> ... -> task_K-1

    If a vehicle has only 1 task, the DAG is a single subtask (degenerate
    but valid). If n_subtasks_target is given, we cycle through the
    vehicle's tasks to reach that count.
    """
    # Map original VehicleID -> framework vid (post-reindex)
    veh_ids = [v.vid for v in vehicles]
    avn_subset = avn_df[avn_df["VehicleID"].isin(
        avn_df["VehicleID"].unique()[:max(veh_ids) + 1]
    )].copy()

    # Build per-vehicle task lists (in arrival order)
    per_vehicle_tasks: Dict[int, List[dict]] = {}
    for vid_orig, grp in avn_subset.groupby("VehicleID"):
        # vid_orig is the original VehicleID from the CSV. We need to map
        # it to the framework's 0-indexed vid. Since build_real_vehicles
        # assigns vid by sorted order of unique VehicleID, we need the
        # same mapping here.
        pass

    # Build the same VehicleID -> vid mapping used in build_real_vehicles
    unique_vids_sorted = sorted(avn_df["VehicleID"].unique())
    vid_orig_to_idx = {vid_orig: idx
                       for idx, vid_orig in enumerate(unique_vids_sorted)}

    per_vehicle_tasks.clear()
    for vid_orig, grp in avn_df.groupby("VehicleID"):
        if vid_orig not in vid_orig_to_idx:
            continue
        idx = vid_orig_to_idx[vid_orig]
        if idx >= len(vehicles):
            continue
        # Tasks in arrival order, cap at n_subtasks_target if specified
        tasks = grp.sort_values("ArrivalTime_sec").to_dict("records")
        if n_subtasks_target is not None:
            # Cycle through tasks to reach target length
            if len(tasks) > 0:
                tasks = [tasks[i % len(tasks)] for i in range(n_subtasks_target)]
        per_vehicle_tasks[idx] = tasks

    dags: List[DAG] = []
    F_v = cfg.F_vehicle_GHz
    for v in vehicles:
        tasks = per_vehicle_tasks.get(v.vid, [])
        if not tasks:
            # Fallback: synthetic single-subtask DAG
            tasks = [{
                "ServiceTime_sec": 0.07,
                "TaskSize_Mb": 7.0,
            }]

        subtasks: List[Subtask] = []
        edges: List[Tuple[int, int]] = []
        for i, t in enumerate(tasks):
            # C (Mcycles) = ServiceTime_sec * F_v(GHz) * 1000
            # because local_time_s = C_Mc / F_GHz * 1e-3
            svc_sec = float(t.get("ServiceTime_sec",
                                  t.get("ServiceTime_ms", 70.0) / 1000.0))
            C = max(svc_sec * F_v * 1000.0, 1.0)        # Mcycles
            D_in = max(float(t.get("TaskSize_Mb", 7.0)), 0.1)   # Mbits
            D_out = D_in * cfg.out_data_ratio
            parents = [i - 1] if i > 0 else []
            subtasks.append(Subtask(
                sid=i, C=C, D_in=D_in, D_out=D_out,
                parents=parents, children=[],
            ))
            if i > 0:
                edges.append((i - 1, i))
                subtasks[i - 1].children.append(i)

        # Deadline: 1.5x the sum of service times (loose but realistic)
        local_t = [st.C / F_v * 1e-3 for st in subtasks]
        cp_local = float(np.sum(local_t))  # chain -> sum
        T_max = max(cfg.T_max_s, cfg.deadline_factor * cp_local * 1.5)

        dags.append(DAG(
            vid=v.vid,
            dag_id=slot,
            subtasks=subtasks,
            T_max=T_max,
            edges=edges,
        ))

    return dags


# ---------------------------------------------------------------------------
# Config customization for real-data scenario
# ---------------------------------------------------------------------------
def make_real_data_config(base_cfg: SimConfig = None,
                          n_vehicles: int = 489,
                          n_rsus: int = 10,
                          ) -> SimConfig:
    """Return a SimConfig tuned for the real AVN/EV corridor scenario."""
    cfg = base_cfg if base_cfg is not None else SimConfig()
    cfg.V = n_vehicles
    cfg.R = n_rsus
    cfg.area_width_m = 2000.0
    cfg.area_height_m = 100.0
    cfg.block_size_m = 200.0
    cfg.road_width_m = 20.0
    cfg.connectivity_radius_m = 350.0     # corridor is long & thin
    cfg.v_min_kmh = 18.0                  # 5 m/s
    cfg.v_max_kmh = 54.0                  # 15 m/s
    # DAG generation: real data has 1-10 tasks per vehicle (mean 4)
    cfg.N_subtasks = 4
    cfg.C_min_Mc = 50.0
    cfg.C_max_Mc = 200.0
    cfg.D_min_Mbits = 5.0
    cfg.D_max_Mbits = 10.0
    return cfg


# ---------------------------------------------------------------------------
# Convenience: load + build everything in one call
# ---------------------------------------------------------------------------
def load_real_scenario(avn_csv: str,
                       ev_xlsx: str,
                       n_vehicles: int = None,
                       n_rsus: int = 10,
                       seed: int = 42
                       ) -> Tuple[SimConfig, List[Vehicle], List[MECServer]]:
    """Top-level: load both files, build config + vehicles + MEC servers."""
    avn_df = load_avn_tasks(avn_csv)
    ev_df = load_ev_traffic(ev_xlsx, n_rows=5000)   # 5k sample is plenty

    n_vehicles = n_vehicles or avn_df["VehicleID"].nunique()
    cfg = make_real_data_config(n_vehicles=n_vehicles, n_rsus=n_rsus)
    cfg.seed = seed

    vehicles = build_real_vehicles(avn_df, ev_df, cfg,
                                   n_vehicles=n_vehicles, seed=seed)
    mec_servers = build_real_mec_servers(cfg,
                                         area_width_m=cfg.area_width_m,
                                         area_height_m=cfg.area_height_m)
    return cfg, vehicles, mec_servers, avn_df
