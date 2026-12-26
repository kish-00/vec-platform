"""
resource_manager.py
===================
Computes all the physics / metrics that the optimizer and baselines need:

    * uplink transmission rate per (v, s) given current channel + resources
    * subtask service time
    * DAG makespan via longest-path on the topological order
    * energy per subtask (compute + transmit)
    * MEC server load & load imbalance (fleet-level)
    * reliability: mean + variance of makespan via Monte-Carlo channel samples
    * feasibility checks (capacity, bandwidth, power, connectivity, deadline)

All functions are pure - they take Solution / DAG / resource arrays and return
scalars / arrays.  This keeps the optimizer stateless.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from config import SimConfig
from task import DAG, MECServer, Solution, Vehicle


# ---------------------------------------------------------------------------
# Per-link transmission rate (Shannon, Eq. 4 of the spec)
# ---------------------------------------------------------------------------
def uplink_rate(B_mhz: float,
                P_mw: float,
                h_lin: float,
                noise_psd_mw_per_mhz: float,
                interference_mw: float = 0.0) -> float:
    """Uplink rate in Mb/s given B in MHz, P in mW, h in linear, N0 PSD.

    Implements Eq. (4) of the mathematical specification:

        R_{v,s} = B_{v,s} * log2( 1 + P_{v,s} * h_{v,s} / (I_{v,s} + N0 * B) )

    where ``interference_mw`` is I_{v,s}, the aggregate co-channel interference
    power received at MEC *s* from all *other* vehicles transmitting on the same
    spectrum. Under the OFDMA orthogonal-scheduling assumption (each vehicle is
    assigned a disjoint resource block), I_{v,s} = 0 and SINR reduces to SNR;
    this is the default (cfg.interference_model == 'ofdma'). When
    ``interference_model == 'full'``, the caller supplies I_{v,s} per (v, s).
    """
    if B_mhz <= 0 or P_mw <= 0 or h_lin <= 0:
        return 0.0
    noise_in_band = noise_psd_mw_per_mhz * B_mhz
    denom = noise_in_band + max(interference_mw, 0.0)
    sinr = P_mw * h_lin / max(denom, 1e-15)
    if sinr <= 0:
        return 0.0
    rate = B_mhz * np.log2(1.0 + sinr)        # MHz * bits/s/Hz = Mb/s
    # Rate floor to avoid pathological T_tx at cell edge
    from config import MIN_RATE_MBPS
    return max(rate, MIN_RATE_MBPS)


def uplink_rate_matrix(B: np.ndarray,        # (V, R) MHz
                       P: np.ndarray,        # (V, R) mW
                       H: np.ndarray,        # (V, R) linear channel
                       noise_psd_mw_per_mhz: float) -> np.ndarray:
    """Vectorized (V, R) rate matrix in Mb/s."""
    noise_in_band = noise_psd_mw_per_mhz * B
    sinr = P * H / np.maximum(noise_in_band, 1e-15)
    sinr = np.maximum(sinr, 1e-12)
    rate = B * np.log2(1.0 + sinr)
    from config import MIN_RATE_MBPS
    return np.maximum(rate, MIN_RATE_MBPS)


# ---------------------------------------------------------------------------
# Subtask service time and energy
# ---------------------------------------------------------------------------
def compute_service_times(sol: Solution,
                          dag: DAG,
                          vehicle: Vehicle,
                          mec_servers: List[MECServer],
                          H_v: np.ndarray,        # (R,) channel for this v
                          noise_mw: float,
                          kappa_v: float,
                          kappa_mec: float,
                          I_v: np.ndarray = None) -> np.ndarray:
    """Compute per-subtask service time (s). Updates sol.service_times in place.

    For subtask placed locally (x[i] == 0):
        T = C / f     (f in GHz -> Mcycles / GHz = 1e-3 s)
    For subtask placed at MEC s (x[i] == s+1):
        T = D_in / R + C / f

    ``I_v`` is the (R,) array of co-channel interference powers I_{v,s} (mW)
    received at each MEC from the *other* vehicles (Eq. 4). May be ``None``
    (or all-zero) under the OFDMA orthogonal-RB assumption.
    """
    N = dag.N
    T = np.zeros(N)
    for i, st in enumerate(dag.subtasks):
        s_idx = int(sol.x[i])                 # 0 = local, k = MEC k-1
        f = max(sol.f[i], 1e-9)               # GHz
        if s_idx == 0:
            # Local: pure compute
            T_cmp = st.C / f * 1e-3           # Mcycles/GHz = 1e-3 s
            T[i] = T_cmp
            # Energy: kappa * f^2 * C  (C in cycles, f in Hz)
            # Convert: f_GHz -> Hz: f * 1e9 ; C_Mc -> cycles: C * 1e6
            # E = kappa * (f*1e9)^2 * (C*1e6)
            E_cmp = kappa_v * (f * 1e9) ** 2 * (st.C * 1e6)   # J
            sol.energy += E_cmp
        else:
            s = mec_servers[s_idx - 1]
            B = max(sol.B[i], 1e-9)           # MHz
            P = max(sol.P[i], 1e-9)           # mW
            # Use sampled channel h for this vehicle-server pair (if available)
            h = H_v[s_idx - 1] if H_v is not None else 1e-6
            # Interference I_{v,s} for this server (Eq. 4); 0 under OFDMA.
            I_vs = float(I_v[s_idx - 1]) if I_v is not None else 0.0
            R = uplink_rate(B, P, h, noise_mw, interference_mw=I_vs)  # Mb/s
            T_tx = st.D_in / max(R, 1e-6) if R > 0 else 1e6   # s
            T_cmp = st.C / f * 1e-3                     # s
            T[i] = T_tx + T_cmp
            # Energy: transmit P (mW -> W = /1000) * T_tx + compute kappa_mec
            E_tx = P / 1000.0 * T_tx                    # J
            E_cmp = kappa_mec * (f * 1e9) ** 2 * (st.C * 1e6)
            sol.energy += E_tx + E_cmp
    sol.service_times = T
    return T


# ---------------------------------------------------------------------------
# DAG makespan via topological longest-path
# ---------------------------------------------------------------------------
def compute_makespan(sol: Solution, dag: DAG) -> float:
    """Longest path (in time) through the DAG. Updates start/finish arrays.

    Uses the DAG's memoized topological order and parent lists; the inner
    parent-finish reduction is done with a plain Python max over a (short)
    list, which beats the numpy overhead for the typical 5-20 parents case.
    """
    N = dag.N
    order = dag.topological_order()
    finish = np.zeros(N)
    st = sol.service_times
    for i in order:
        parents = dag.parents_of(i)
        if parents:
            f = 0.0
            for p in parents:
                fp = finish[p]
                if fp > f:
                    f = fp
            finish[i] = f + st[i]
        else:
            finish[i] = st[i]
    sol.start_times = np.zeros(N)
    sol.finish_times = finish
    return float(finish.max())


# ---------------------------------------------------------------------------
# Reliability: Monte-Carlo makespan moments
# ---------------------------------------------------------------------------
def estimate_reliability(sol: Solution,
                         dag: DAG,
                         vehicle: Vehicle,
                         mec_servers: List[MECServer],
                         H_samples: np.ndarray,        # (S, R) for this vehicle
                         noise_mw: float,
                         cfg: SimConfig,
                         I_v: np.ndarray = None) -> Tuple[float, float, float]:
    """Return (mean_makespan, var_makespan, deadline_violation_prob).

    H_samples: shape (S, R)  - S channel realizations for the vehicle's links
    to each MEC.  For each sample we re-evaluate the makespan with the same
    placement and CPU allocation, but re-rate the uplink given the new h.

    Vectorized over S samples for speed.  The DAG topology (topological order
    and parent lists) is read from the DAG's memoized caches, so repeated
    reliability evaluations of the same DAG pay the topology cost only once.

    ``I_v`` is the (R,) per-MEC interference power vector (Eq. 4); ``None``
    means OFDMA (I_{v,s}=0).

    The returned ``deadline_violation_prob`` is the pure Monte-Carlo estimate
    of Pr(makespan > T_max) (Eq. 21 of the spec), in [0, 1].  The
    risk-bounded chance-constraint slack of Eq. (29) -- mu + beta*sigma vs
    T_max -- is stored separately on the solution as ``sol.safety_slack`` so
    the optimizer can use it as a smooth penalty without polluting the
    spec-defined J_R metric.
    """
    S = H_samples.shape[0]
    if S == 0:
        # Degenerate: use deterministic
        mk = compute_makespan(sol, dag)
        sol.safety_slack = max(0.0, (mk - dag.T_max) / max(dag.T_max, 1e-9))
        return mk, 0.0, 1.0 if mk > dag.T_max else 0.0

    N = dag.N
    order = dag.topological_order()
    # parents list per node (memoized on the DAG)
    parents_per_node = [dag.parents_of(i) for i in range(N)]

    # Precompute per-subtask parameters
    s_idx_arr = np.array([int(sol.x[i]) for i in range(N)])
    is_offload = s_idx_arr > 0
    C_arr = np.array([dag.subtasks[i].C for i in range(N)])
    D_arr = np.array([dag.subtasks[i].D_in for i in range(N)])
    f_arr = np.maximum(sol.f, 1e-9)
    B_arr = np.maximum(sol.B, 1e-9)
    P_arr = np.maximum(sol.P, 1e-9)
    # T_cmp is the same across samples
    T_cmp = C_arr / f_arr * 1e-3                              # (N,)
    off_idx = np.where(is_offload)[0]
    n_off = off_idx.size

    # Precompute the constant parts of the per-sample transmission time.
    # T_tx[k, j] = D_j / rate(B_j, P_j, h_kj, N0 + I).  We vectorize the rate
    # over all S samples x n_off offloaded links at once.
    if n_off > 0:
        B_off = B_arr[off_idx]
        P_off = P_arr[off_idx]
        D_off = D_arr[off_idx]
        serv_off_idx = s_idx_arr[off_idx] - 1                 # MEC index per offloaded subtask
        # H_samples: (S, R) -> pick the column for each offloaded subtask's MEC
        h_all = H_samples[:, serv_off_idx]                     # (S, n_off)
        noise_in_band = noise_mw * B_off                       # (n_off,)
        # Interference per offloaded subtask's MEC (Eq. 4); 0 under OFDMA.
        if I_v is not None:
            I_off = I_v[serv_off_idx]                          # (n_off,)
        else:
            I_off = 0.0
        denom = noise_in_band + I_off
        sinr_all = P_off * h_all / np.maximum(denom, 1e-15)
        sinr_all = np.maximum(sinr_all, 1e-12)                 # (S, n_off)
        rate_all = B_off * np.log2(1.0 + sinr_all)             # (S, n_off)
        from config import MIN_RATE_MBPS
        rate_all = np.maximum(rate_all, MIN_RATE_MBPS)
        T_tx_all = D_off / rate_all                            # (S, n_off)

    makespans = np.zeros(S)
    for k in range(S):
        T = T_cmp.copy()
        if n_off > 0:
            T[off_idx] += T_tx_all[k]
        # Longest path (topological order) -- tight Python loop using cached
        # parent lists.  For the typical 5-20 node DAG this is faster than
        # building numpy temporaries.
        finish = [0.0] * N
        mk = 0.0
        for i in order:
            parents = parents_per_node[i]
            if parents:
                f = 0.0
                for p in parents:
                    fp = finish[p]
                    if fp > f:
                        f = fp
                fi = f + T[i]
            else:
                fi = T[i]
            finish[i] = fi
            if fi > mk:
                mk = fi
        makespans[k] = mk

    mu = float(makespans.mean())
    var = float(makespans.var())
    sigma = float(np.sqrt(max(var, 0.0)))
    # ---- Eq. (21): pure Monte-Carlo deadline violation probability ----
    # This is the spec-defined J_R component: Pr(T^{DAG}_{v,k} > T^{max}_{v,k}).
    mc_violation = float(np.mean(makespans > dag.T_max))
    # ---- Eq. (29): risk-bounded chance-constraint slack ----
    # Stored separately on the solution so the optimizer (CP-RBD) can use it as
    # a smooth penalty during search, without conflating it with the reported
    # probabilistic J_R.  0 when the chance constraint mu + beta*sigma <= T_max
    # holds, positive otherwise.
    beta = cfg.beta_safety
    sol.safety_slack = max(0.0, (mu + beta * sigma - dag.T_max) / max(dag.T_max, 1e-9))
    return mu, var, mc_violation


# ---------------------------------------------------------------------------
# Fleet-level load imbalance
# ---------------------------------------------------------------------------
def fleet_load_imbalance(solutions: List[Solution],
                         mec_servers: List[MECServer]) -> float:
    """Compute the normalized variance of per-MEC server utilization.

    U_s = (sum of allocated CPU on server s) / F_max_s.  Utilization is NOT
    clipped: values >1 mean the server is overloaded, which is exactly the
    imbalance signal we want CP-RBD to spread out.  (A previous version clipped
    at 1.5, which collapsed every overloaded server to the same value and made
    the metric identically zero whenever the fleet was saturated.)

    Returns sum_s (U_s - mean_U)^2 -- a non-negative dispersion index that is
    0 iff load is perfectly balanced and grows with both overload and skew.
    """
    R = len(mec_servers)
    if R == 0:
        return 0.0
    load = np.zeros(R)
    cap = np.array([s.F_max for s in mec_servers])
    n_offloaded = 0
    for sol in solutions:
        for i, st in enumerate(sol.dag.subtasks):
            s_idx = int(sol.x[i])
            if s_idx > 0:
                load[s_idx - 1] += sol.f[i]
                n_offloaded += 1
    if n_offloaded == 0:
        # Nothing offloaded -> no edge load -> imbalance is vacuously 0.
        return 0.0
    utilization = load / np.maximum(cap, 1e-9)
    mean_u = utilization.mean()
    return float(np.sum((utilization - mean_u) ** 2))


# ---------------------------------------------------------------------------
# Feasibility checks
# ---------------------------------------------------------------------------
def check_capacity(sol: Solution,
                   dag: DAG,
                   mec_servers: List[MECServer]) -> bool:
    """Per-server total allocated CPU <= F_max."""
    R = len(mec_servers)
    load = np.zeros(R)
    for i in range(dag.N):
        s_idx = int(sol.x[i])
        if s_idx > 0:
            load[s_idx - 1] += sol.f[i]
    return bool(np.all(load <= np.array([s.F_max for s in mec_servers]) + 1e-9))


def check_bandwidth(solutions: List[Solution],
                    vehicles: List[Vehicle],
                    mec_servers: List[MECServer]) -> bool:
    """Per-MEC sum of allocated bandwidth (across all vehicles) <= B_max."""
    R = len(mec_servers)
    bw = np.zeros(R)
    for sol in solutions:
        for i in range(sol.dag.N):
            s_idx = int(sol.x[i])
            if s_idx > 0:
                bw[s_idx - 1] += sol.B[i]
    return bool(np.all(bw <= np.array([s.B_max for s in mec_servers]) + 1e-6))


def check_connectivity(sol: Solution,
                       A_v: np.ndarray) -> bool:
    """Each offloaded subtask must be on a reachable MEC."""
    for i in range(sol.dag.N):
        s_idx = int(sol.x[i])
        if s_idx > 0 and A_v[s_idx - 1] == 0:
            return False
    return True


# ---------------------------------------------------------------------------
# Continuous resource allocation (water-filling heuristic)
# ---------------------------------------------------------------------------
def allocate_resources_continuously(sol: Solution,
                                    dag: DAG,
                                    vehicle: Vehicle,
                                    mec_servers: List[MECServer],
                                    H_v: np.ndarray,
                                    noise_mw: float,
                                    cfg: SimConfig,
                                    I_v: np.ndarray = None) -> None:
    """Water-filling / proportional heuristic for f, P, B.

    CPU:
        * Local: each subtask gets F_vehicle (concurrent, no time-sharing).
          In practice we split equally among simultaneously-runnable subtasks,
          but since DAG subtasks rarely run concurrently in our serial model,
          we give each its full vehicle CPU.
        * MEC: server's capacity is divided among its assigned subtasks
          proportionally to their cycle demand C.
    Bandwidth:
        * For each (vehicle, MEC) link, B_max of that server is divided among
          offloaded subtasks proportionally to D_in.
    Power:
        * Set to P_max for all offloaded subtasks (simple but realistic).

    ``I_v`` is the (R,) per-MEC interference power vector for this vehicle
    (Eq. 4); ``None`` means OFDMA (I_{v,s}=0).
    """
    N = dag.N
    # Reset energy before recompute
    sol.energy = 0.0

    # Precompute per-subtask attribute arrays once (avoids thousands of
    # dag.subtasks[i].C / .D_in attribute lookups inside the trial loop).
    x_int = sol.x.astype(int)
    C_arr = np.array([dag.subtasks[i].C for i in range(N)])
    D_arr = np.array([dag.subtasks[i].D_in for i in range(N)])

    # 1) CPU allocation.  Local subtasks get the full vehicle CPU; MEC
    # subtasks share their server's pool proportionally to C.  We group by
    # server with a single pass instead of R passes over all subtasks.
    sol.f = np.where(x_int == 0, vehicle.F_v, 0.0)
    R = len(mec_servers)
    # total C demand per server (bins 1..R; ignore bin 0 = local)
    total_C_per_srv = np.bincount(x_int, weights=C_arr, minlength=R + 1)
    for s_id in range(1, R + 1):
        tot = total_C_per_srv[s_id]
        if tot <= 0:
            continue
        mask = x_int == s_id
        F_pool = mec_servers[s_id - 1].F_max * 0.95
        sol.f[mask] = F_pool * (C_arr[mask] / tot)

    # 2) Bandwidth allocation (per vehicle-MEC link), grouped the same way.
    sol.B = np.zeros(N)
    total_D_per_srv = np.bincount(x_int, weights=D_arr, minlength=R + 1)
    for s_id in range(1, R + 1):
        tot = total_D_per_srv[s_id]
        if tot <= 0:
            continue
        mask = x_int == s_id
        B_pool = mec_servers[s_id - 1].B_max * 0.95
        sol.B[mask] = B_pool * (D_arr[mask] / tot)

    # 3) Power: max for all offloaded subtasks
    sol.P = np.where(x_int > 0, vehicle.P_max, 0.0)

    # 4) Compute service times & energy
    compute_service_times(sol, dag, vehicle, mec_servers,
                          H_v, noise_mw, cfg.kappa_vehicle, cfg.kappa_mec,
                          I_v=I_v)


# ---------------------------------------------------------------------------
# Critical path identification
# ---------------------------------------------------------------------------
def critical_path(sol: Solution, dag: DAG) -> List[int]:
    """Return list of subtask indices on the longest (critical) path."""
    N = dag.N
    order = dag.topological_order()
    # longest path ending at each node
    L = np.zeros(N)
    parent_on_path = -np.ones(N, dtype=int)
    for i in order:
        if dag.subtasks[i].parents:
            best = -np.inf
            best_p = -1
            for p in dag.subtasks[i].parents:
                if L[p] > best:
                    best = L[p]
                    best_p = p
            L[i] = best + sol.service_times[i]
            parent_on_path[i] = best_p
        else:
            L[i] = sol.service_times[i]
    # Backtrack from argmax
    end = int(np.argmax(L))
    path = [end]
    while parent_on_path[end] >= 0:
        end = int(parent_on_path[end])
        path.append(end)
    path.reverse()
    return path


# ---------------------------------------------------------------------------
# Fleet-level co-channel interference (Eq. 4, I_{v,s} term)
# ---------------------------------------------------------------------------
def compute_interference_matrix(sols: List[Solution],
                                vehicles: List[Vehicle],
                                mec_servers: List[MECServer],
                                H: np.ndarray,             # (V, R) linear channel
                                cfg: SimConfig) -> np.ndarray:
    """Return the (V, R) interference power matrix I_{v,s} in mW.

    Implements I_{v,s} = sum_{u != v, u transmits to s} P_{u,s} * h_{u,s},
    i.e. the aggregate co-channel received power at MEC *s* coming from every
    *other* vehicle that has at least one subtask offloaded to *s*. This is the
    interference term of Eq. (4) when the network does NOT schedule vehicles on
    orthogonal resource blocks.

    Under ``cfg.interference_model == 'ofdma'`` this returns all zeros, which
    is the orthogonal-RB assumption (each vehicle gets a disjoint sub-band, so
    there is no inter-vehicle co-channel interference).
    """
    V = len(vehicles)
    R = len(mec_servers)
    I = np.zeros((V, R))
    if cfg.interference_model != 'full':
        return I

    # Total received power at each MEC from each vehicle: P_max * h_{v,s} if v
    # offloads anything to s, else 0.  (We use P_max because the heuristic
    # assigns every offloaded subtask the vehicle's full transmit power.)
    recv = np.zeros((V, R))
    for v_idx, sol in enumerate(sols):
        x_int = sol.x.astype(int)
        offloaded_servers = set(int(s) for s in x_int if s > 0)
        for s_id in offloaded_servers:
            recv[v_idx, s_id - 1] = vehicles[v_idx].P_max * H[v_idx, s_id - 1]

    # I_{v,s} = sum over u != v of recv[u, s]
    col_sum = recv.sum(axis=0)               # (R,) total per MEC
    for v_idx in range(V):
        I[v_idx, :] = col_sum - recv[v_idx, :]
    return np.maximum(I, 0.0)

