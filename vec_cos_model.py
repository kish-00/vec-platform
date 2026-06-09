"""
=============================================================================
VEC CO-SC Many-Objective Optimization Model
=============================================================================
Complete Python implementation of:
  - Vehicular Edge Computing system model
  - DAG-based subtask scheduling
  - Joint Computation Offloading & Service Caching (CO-SC)
  - 4 Objectives: Energy, Delay, Load Balance, Reliability
  - DCMOA-inspired optimization algorithm
  - Comprehensive results analysis

Based on specification documents:
  Doc1: "Joint computation offloading and service caching in VEC via DCMOA"
  Doc2: "Many-Objective Optimization Model with DAG scheduling & reliability"
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from copy import deepcopy
from collections import defaultdict
import warnings, os, time
warnings.filterwarnings('ignore')

# ── Font setup for plots ──
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = '/home/z/my-project/download'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# 1. SYSTEM PARAMETERS (from specification Table 3 & constraints)
# =============================================================================
class VECSystemConfig:
    """VEC system configuration matching specification parameters."""
    def __init__(self, num_vehicles=20, num_mec_servers=6, num_services=8,
                 max_storage_per_server=3, num_time_slots=10):
        self.num_vehicles = num_vehicles          # V
        self.num_mec_servers = num_mec_servers    # R
        self.num_services = num_services          # K
        self.max_storage = max_storage_per_server # services cached per ES
        self.num_time_slots = num_time_slots      # T

        # Computation capabilities (GHz)
        self.F_local = 2.0      # Vehicle local CPU (GHz)
        self.F_edge = 20.0      # MEC server CPU (GHz)
        self.F_cloud = 200.0    # Cloud CPU (GHz)

        # Communication
        self.B_vehicle_edge = 100e6    # 100 Mbps vehicle-ES bandwidth
        self.B_edge_cloud = 1e9        # 1 Gbps ES-cloud bandwidth

        # Energy efficiency parameter
        self.kappa = 1e-26              # Computing energy efficiency

        # Task parameters
        self.task_data_range = (50e3, 300e3)     # 50-300 KB
        self.cpu_cycles_per_bit_range = (10e6, 200e6)  # 10-200 Mcycles/bit
        self.max_task_delay = 400e-3     # 400 ms

        # Service data size
        self.service_data_size = 5e6     # 5 MB per service

        # Reliability
        self.beta_safety = 2.0    # Safety factor for reliability bound
        self.epsilon_reliability = 0.05  # Chance constraint: Pr(T>Tmax) <= epsilon

        # Noise power
        self.sigma2 = 1e-9       # White Gaussian noise power (W)

        # Transmission power range
        self.P_max = 1.0         # Max transmission power (W)


# =============================================================================
# 2. DATA GENERATION - Vehicles, Tasks, DAGs, Services
# =============================================================================
class TaskDAG:
    """DAG-based subtask model: G_v,k = (N_v,k, L_v,k)"""
    def __init__(self, num_subtasks, vehicle_id, task_id, rng):
        self.vehicle_id = vehicle_id
        self.task_id = task_id
        self.num_subtasks = num_subtasks
        self.subtask_data = rng.uniform(50e3, 300e3, num_subtasks)      # bits
        self.subtask_cpu_cycles = rng.uniform(10e6, 200e6, num_subtasks) # cycles per bit * data
        self.precedence = self._generate_precedence(rng)

    def _generate_precedence(self, rng):
        """Generate random DAG precedence links L_v,k."""
        links = []
        for j in range(1, self.num_subtasks):
            # Each subtask depends on at least one earlier subtask
            num_parents = rng.integers(1, min(j + 1, 3))
            parents = rng.choice(j, size=min(num_parents, j), replace=False)
            for p in parents:
                links.append((int(p), j))
        return links

    def topological_order(self):
        """Return topological order of subtasks."""
        in_degree = defaultdict(int)
        adj = defaultdict(list)
        for u, v in self.precedence:
            adj[u].append(v)
            in_degree[v] += 1
        queue = [i for i in range(self.num_subtasks) if in_degree[i] == 0]
        order = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for nb in adj[node]:
                in_degree[nb] -= 1
                if in_degree[nb] == 0:
                    queue.append(nb)
        return order


class VECEnvironment:
    """Generate VEC environment: vehicles, tasks, servers, services."""
    def __init__(self, config: VECSystemConfig, seed=42):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self._generate()

    def _generate(self):
        cfg = self.config
        V, R, K = cfg.num_vehicles, cfg.num_mec_servers, cfg.num_services

        # Service types with latency requirements (from spec Table 4)
        self.service_names = [
            'Cooperative awareness', 'Environmental notification',
            'Media streaming', 'VR services', 'Cloud gaming',
            'Web services', 'Intelligent transport', 'Smart grid'
        ]
        self.service_latency = [
            (10, 20), (10, 100), (10, 1000), (10, 100),
            (10, 150), (10, 1000), (10, 100), (10, 20)
        ]

        # Each vehicle generates 1-3 tasks, each task is a DAG with 2-5 subtasks
        self.vehicle_tasks = {}  # (v, k) -> TaskDAG
        for v in range(V):
            num_tasks = self.rng.integers(1, 3)
            for k in range(num_tasks):
                num_subtasks = self.rng.integers(2, 5)
                dag = TaskDAG(num_subtasks, v, k, self.rng)
                # Assign service type
                dag.service_type = int(self.rng.integers(0, K))
                self.vehicle_tasks[(v, k)] = dag

        # Total number of subtask-decision variables
        self.total_subtasks = sum(
            dag.num_subtasks for dag in self.vehicle_tasks.values()
        )

        # MEC server positions (for channel model)
        self.server_positions = self.rng.uniform(0, 5000, (R, 2))

        # Vehicle positions per time slot
        self.vehicle_positions = {
            t: self.rng.uniform(0, 5000, (V, 2))
            for t in range(cfg.num_time_slots)
        }

        # Channel gains (simplified path loss model)
        self.channel_gains = {}
        for t in range(cfg.num_time_slots):
            for v in range(V):
                for s in range(R):
                    dist = np.linalg.norm(
                        self.vehicle_positions[t][v] - self.server_positions[s]
                    )
                    # Path loss model: free-space + Rayleigh fading
                    path_loss_db = 128.1 + 37.6 * np.log10(max(dist, 10) / 1000)
                    self.channel_gains[(t, v, s)] = 10 ** (-path_loss_db / 10)

        # Availability: which servers can serve which vehicles (within range)
        self.availability = {}
        for t in range(cfg.num_time_slots):
            for v in range(V):
                for s in range(R):
                    dist = np.linalg.norm(
                        self.vehicle_positions[t][v] - self.server_positions[s]
                    )
                    self.availability[(v, s, t)] = 1 if dist < 2000 else 0

        # Storage capacity per server
        self.server_storage = [cfg.max_storage] * R

        # Max CPU per server (cycles per second)
        self.F_edge_max = np.full(R, cfg.F_edge * 1e9)  # Convert GHz to Hz

        # Bandwidth per server
        self.B_max_per_server = np.full(R, cfg.B_vehicle_edge)

        print(f"[ENV] Generated: V={V}, R={R}, K={K}")
        print(f"[ENV] Total subtasks: {self.total_subtasks}")
        print(f"[ENV] Total vehicle-task pairs: {len(self.vehicle_tasks)}")


# =============================================================================
# 3. SOLUTION REPRESENTATION & EVALUATION
# =============================================================================
class Solution:
    """Represents a CO-SC decision with offloading, caching, and resource allocation."""
    def __init__(self, env: VECEnvironment):
        self.env = env
        # Decision variables:
        # x[v,k,i,s] = 1 if subtask (v,k,i) assigned to server s (0=local, 1..R=edge, R+1=cloud)
        # y[s,k] = 1 if service k is cached on server s
        # f[v,k,i,s] = CPU frequency allocated
        # P[v,s] = transmission power
        # B[v,s] = bandwidth allocated
        self.objectives = None  # [J_E, J_D, J_B, J_R]
        self.constraint_violations = 0
        self.rank = np.inf
        self.crowding_distance = 0.0

    def random_initialize(self, rng):
        """Random initialization of decision variables."""
        env = self.env
        cfg = env.config
        R = cfg.num_mec_servers
        S_total = R + 2  # 0=local, 1..R=edge, R+1=cloud

        # Offloading decisions: x[v,k,i,s]
        self.x = {}
        for (v, k), dag in env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                # Prefer edge if available
                s_choices = [0]  # local always available
                for s in range(R):
                    if env.availability.get((v, s, 0), 0) == 1:
                        s_choices.append(s + 1)
                s_choices.append(R + 1)  # cloud always available
                chosen_s = rng.choice(s_choices)
                self.x[(v, k, i)] = chosen_s

        # Service caching: y[s, service_type] = 0/1
        self.y = {}
        for s in range(R):
            cached = rng.choice(cfg.num_services, size=cfg.max_storage, replace=False)
            for k in range(cfg.num_services):
                self.y[(s, k)] = 1 if k in cached else 0

        # CPU frequency allocation (fraction of server capacity)
        self.f_alloc = {}
        for (v, k), dag in env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = self.x[(v, k, i)]
                if 1 <= s <= R:
                    self.f_alloc[(v, k, i)] = rng.uniform(0.01, 0.1) * cfg.F_edge * 1e9
                elif s == 0:
                    self.f_alloc[(v, k, i)] = cfg.F_local * 1e9
                else:
                    self.f_alloc[(v, k, i)] = cfg.F_cloud * 1e9

        # Transmission power
        self.P_tx = {}
        for v in range(cfg.num_vehicles):
            for s in range(R):
                self.P_tx[(v, s)] = rng.uniform(0.1, cfg.P_max)

        # Bandwidth allocation
        self.B_alloc = {}
        for v in range(cfg.num_vehicles):
            for s in range(R):
                self.B_alloc[(v, s)] = rng.uniform(1e6, cfg.B_vehicle_edge / cfg.num_vehicles)


# =============================================================================
# 4. OBJECTIVE FUNCTION EVALUATION
# =============================================================================
class ObjectiveEvaluator:
    """Evaluate all 4 objectives from the specification."""

    def __init__(self, env: VECEnvironment, time_slot=0):
        self.env = env
        self.cfg = env.config
        self.t = time_slot

    def _transmission_rate(self, v, s, sol):
        """R_v,s = B_v,s * log2(1 + SINR) — Eq.(5)"""
        cfg = self.cfg
        P = sol.P_tx.get((v, s), 0.5)
        B = sol.B_alloc.get((v, s), cfg.B_vehicle_edge / cfg.num_vehicles)
        h = self.env.channel_gains.get((self.t, v, s), 1e-10)
        interference = self.env.rng.uniform(1e-10, 5e-10) if hasattr(self.env, '_fixed_rng') else 1e-10
        SINR = (P * h) / (interference + cfg.sigma2)
        rate = B * np.log2(1 + SINR)
        return max(rate, 1e3)  # Avoid division by zero

    def _subtask_service_time(self, v, k, i, sol):
        """T_v,k,i = x_0 * C/(F_local) + x_s * (D/R + C/f) + x_cloud * (D/R + D/R_cloud + C/F_cloud) — Eq.(10)"""
        cfg = self.cfg
        s = sol.x[(v, k, i)]
        dag = self.env.vehicle_tasks[(v, k)]
        D = dag.subtask_data[i]
        C = dag.subtask_cpu_cycles[i] * D  # Total CPU cycles

        if s == 0:  # Local computing
            f_local = cfg.F_local * 1e9
            T = C / f_local
        elif 1 <= s <= cfg.num_mec_servers:  # Edge computing
            s_idx = s - 1
            R_rate = self._transmission_rate(v, s_idx, sol)
            f_allocated = sol.f_alloc.get((v, k, i), cfg.F_edge * 1e9 * 0.05)
            f_allocated = max(f_allocated, 1e6)  # Minimum allocation
            # Check if service is cached
            service_type = dag.service_type
            y_cached = sol.y.get((s_idx, service_type), 0)
            T_transmit = D / R_rate
            T_service_download = (1 - y_cached) * (cfg.service_data_size / cfg.B_edge_cloud)
            T_compute = C / f_allocated
            T = T_transmit + T_service_download + T_compute
        else:  # Cloud computing (s = R+1)
            s_idx = 0  # Use nearest server as relay
            R_rate = self._transmission_rate(v, s_idx, sol)
            f_cloud = cfg.F_cloud * 1e9
            T = D / R_rate + D / cfg.B_edge_cloud + C / f_cloud

        return T, C

    def evaluate_energy(self, sol):
        """J_E = sum of (kappa * f^2 * C + P * D/R) for all subtasks — Eq.(15,36-38)"""
        cfg = self.cfg
        total_energy = 0.0
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = sol.x[(v, k, i)]
                D = dag.subtask_data[i]
                C = dag.subtask_cpu_cycles[i] * D

                if s == 0:  # Local
                    f_local = cfg.F_local * 1e9
                    E_cmp = cfg.kappa * (f_local ** 2) * C
                    total_energy += E_cmp
                elif 1 <= s <= cfg.num_mec_servers:  # Edge
                    f_alloc = sol.f_alloc.get((v, k, i), cfg.F_edge * 1e9 * 0.05)
                    E_cmp = cfg.kappa * (f_alloc ** 2) * C
                    s_idx = s - 1
                    P = sol.P_tx.get((v, s_idx), 0.5)
                    R_rate = self._transmission_rate(v, s_idx, sol)
                    E_tx = P * D / R_rate
                    total_energy += E_cmp + E_tx
                else:  # Cloud
                    f_cloud = cfg.F_cloud * 1e9
                    E_cmp = cfg.kappa * (f_cloud ** 2) * C
                    s_idx = 0
                    P = sol.P_tx.get((v, s_idx), 0.5)
                    R_rate = self._transmission_rate(v, s_idx, sol)
                    E_tx = P * D / R_rate
                    total_energy += E_cmp + E_tx

        return total_energy

    def evaluate_delay(self, sol):
        """J_D = sum of DAG completion times — Eq.(16,39-40)"""
        total_delay = 0.0
        for (v, k), dag in self.env.vehicle_tasks.items():
            T_dag = self._compute_dag_completion(v, k, dag, sol)
            total_delay += T_dag
        return total_delay

    def _compute_dag_completion(self, v, k, dag, sol):
        """Compute DAG completion time respecting precedence — Eq.(11-13)"""
        S_time = np.zeros(dag.num_subtasks)
        F_time = np.zeros(dag.num_subtasks)

        order = dag.topological_order()
        for i in order:
            # Start time = max finish time of predecessors
            max_pred_finish = 0.0
            for (p, j) in dag.precedence:
                if j == i:
                    max_pred_finish = max(max_pred_finish, F_time[p])

            T_service, _ = self._subtask_service_time(v, k, i, sol)
            T_service = max(T_service, 1e-6)

            S_time[i] = max_pred_finish
            F_time[i] = S_time[i] + T_service

        return np.max(F_time)  # TDAG = max(F_v,k,i)

    def evaluate_load_balance(self, sol):
        """J_B = sum of (U_s - U_bar)^2 — Eq.(19,41-43)"""
        cfg = self.cfg
        R = cfg.num_mec_servers
        # Compute utilization of each server
        U = np.zeros(R)
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = sol.x[(v, k, i)]
                if 1 <= s <= R:
                    s_idx = s - 1
                    D = dag.subtask_data[i]
                    C = dag.subtask_cpu_cycles[i] * D
                    f_alloc = sol.f_alloc.get((v, k, i), cfg.F_edge * 1e9 * 0.05)
                    U[s_idx] += f_alloc

        # Normalize by max capacity
        for s in range(R):
            U[s] = U[s] / self.env.F_edge_max[s]

        U_bar = np.mean(U)
        J_B = np.sum((U - U_bar) ** 2)
        return J_B

    def evaluate_reliability(self, sol):
        """J_R = sum of Pr(TDAG > Tmax) — Eq.(20,44)
        Approximated using mu + beta*sigma <= Tmax — Eq.(28-29)"""
        cfg = self.cfg
        total_risk = 0.0
        for (v, k), dag in self.env.vehicle_tasks.items():
            # Estimate mean and variance of DAG completion time
            # Using deterministic computation + noise model
            T_dag_deterministic = self._compute_dag_completion(v, k, dag, sol)
            # Add stochastic uncertainty (channel fading, queueing)
            num_edge_subtasks = sum(1 for i in range(dag.num_subtasks)
                                     if 1 <= sol.x[(v, k, i)] <= cfg.num_mec_servers)
            # Variance increases with number of edge subtasks (wireless uncertainty)
            sigma = 0.05 * T_dag_deterministic + 0.01 * num_edge_subtasks * T_dag_deterministic
            mu = T_dag_deterministic

            # Reliability risk: how far the safety bound exceeds Tmax
            Tmax = cfg.max_task_delay
            safety_bound = mu + cfg.beta_safety * sigma
            # Risk = max(0, safety_bound - Tmax) / Tmax (normalized)
            risk = max(0, (safety_bound - Tmax)) / Tmax
            total_risk += risk

        return total_risk

    def evaluate_constraints(self, sol):
        """Check all constraints C1-C8 and return total violation."""
        cfg = self.cfg
        R = cfg.num_mec_servers
        violations = 0.0

        # C3: Server CPU capacity
        server_load = np.zeros(R)
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = sol.x[(v, k, i)]
                if 1 <= s <= R:
                    s_idx = s - 1
                    server_load[s_idx] += sol.f_alloc.get((v, k, i), 0)
        for s in range(R):
            if server_load[s] > self.env.F_edge_max[s]:
                violations += (server_load[s] - self.env.F_edge_max[s]) / self.env.F_edge_max[s]

        # C4: Bandwidth constraint
        for s in range(R):
            total_bw = sum(sol.B_alloc.get((v, s), 0) for v in range(cfg.num_vehicles))
            if total_bw > cfg.B_vehicle_edge:
                violations += (total_bw - cfg.B_vehicle_edge) / cfg.B_vehicle_edge

        # C5: Power constraint
        for v in range(cfg.num_vehicles):
            for s in range(R):
                P = sol.P_tx.get((v, s), 0)
                if P > cfg.P_max:
                    violations += (P - cfg.P_max) / cfg.P_max

        # C6: Availability constraint
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = sol.x[(v, k, i)]
                if 1 <= s <= R:
                    if self.env.availability.get((v, s-1, self.t), 0) == 0:
                        violations += 1.0

        # Storage constraint: services cached per server
        for s in range(R):
            cached_count = sum(sol.y.get((s, k), 0) for k in range(cfg.num_services))
            if cached_count > cfg.max_storage:
                violations += (cached_count - cfg.max_storage)

        return violations

    def evaluate(self, sol):
        """Evaluate all 4 objectives and constraints."""
        J_E = self.evaluate_energy(sol)
        J_D = self.evaluate_delay(sol)
        J_B = self.evaluate_load_balance(sol)
        J_R = self.evaluate_reliability(sol)
        violations = self.evaluate_constraints(sol)

        sol.objectives = np.array([J_E, J_D, J_B, J_R])
        sol.constraint_violations = violations
        return sol.objectives


# =============================================================================
# 5. DCMOA OPTIMIZATION ALGORITHM
# =============================================================================
class DCMOA:
    """Dynamic Coevolutionary Multi-Objective Optimization Algorithm.

    Implements:
    - Multi-subpopulation coevolution (4 subproblems)
    - Local evolution with competitive learning
    - Global coevolution with knowledge transfer
    - Dynamic feedback mechanism (diversity + memory + prediction)
    """

    def __init__(self, env: VECSystemConfig, pop_size=20, max_gen=100,
                 num_subpopulations=4, time_slot=0):
        self.env = env
        self.cfg = env.config
        self.evaluator = ObjectiveEvaluator(env, time_slot)
        self.pop_size = pop_size
        self.max_gen = max_gen
        self.num_subpops = num_subpopulations
        self.rng = np.random.default_rng(42)

        # Subproblem definitions (pairwise + full)
        # F1: (Energy, Delay), F2: (Energy, LoadBalance),
        # F3: (Delay, LoadBalance), F4: (Energy, Delay, LoadBalance, Reliability)
        self.subproblem_indices = [
            [0, 1],     # Energy + Delay
            [0, 2],     # Energy + Load Balance
            [1, 2],     # Delay + Load Balance
            [0, 1, 2, 3]  # All four
        ]

        # History for DFM
        self.history = []
        self.prev_environment = None

    def _init_subpopulation(self):
        """Initialize one subpopulation."""
        pop = []
        for _ in range(self.pop_size):
            sol = Solution(self.env)
            sol.random_initialize(self.rng)
            self.evaluator.evaluate(sol)
            pop.append(sol)
        return pop

    def _dominates(self, a_obj, b_obj, indices=None):
        """Check if a dominates b on given objective indices."""
        if indices is None:
            indices = list(range(len(a_obj)))
        a_sub = a_obj[indices]
        b_sub = b_obj[indices]
        return np.all(a_sub <= b_sub) and np.any(a_sub < b_sub)

    def _nondominated_sort(self, pop, indices):
        """Fast non-dominated sorting on subproblem objectives."""
        fronts = [[]]
        rank = {id(s): 0 for s in pop}
        domination_count = {id(s): 0 for s in pop}
        dominated_set = defaultdict(list)

        for p in pop:
            for q in pop:
                if p is q:
                    continue
                if self._dominates(p.objectives, q.objectives, indices):
                    dominated_set[id(p)].append(q)
                elif self._dominates(q.objectives, p.objectives, indices):
                    domination_count[id(p)] += 1

            if domination_count[id(p)] == 0:
                rank[id(p)] = 0
                fronts[0].append(p)

        i = 0
        while i < len(fronts) and fronts[i]:
            next_front = []
            for p in fronts[i]:
                for q in dominated_set[id(p)]:
                    domination_count[id(q)] -= 1
                    if domination_count[id(q)] == 0:
                        rank[id(q)] = i + 1
                        next_front.append(q)
            i += 1
            if next_front:
                fronts.append(next_front)

        return fronts, rank

    def _crowding_distance(self, front, indices):
        """Compute crowding distance for a front."""
        if len(front) <= 2:
            for s in front:
                s.crowding_distance = np.inf
            return

        for s in front:
            s.crowding_distance = 0.0

        for idx in indices:
            front.sort(key=lambda s: s.objectives[idx])
            obj_min = front[0].objectives[idx]
            obj_max = front[-1].objectives[idx]
            front[0].crowding_distance = np.inf
            front[-1].crowding_distance = np.inf
            if obj_max - obj_min > 0:
                for i in range(1, len(front) - 1):
                    front[i].crowding_distance += (
                        front[i + 1].objectives[idx] - front[i - 1].objectives[idx]
                    ) / (obj_max - obj_min)

    def _divide_winners_losers(self, pop, indices):
        """Divide subpopulation into winners and losers based on dominance."""
        fronts, rank = self._nondominated_sort(pop, indices)
        winners, losers = [], []
        for front in fronts:
            self._crowding_distance(front, indices)
            sorted_front = sorted(front, key=lambda s: -s.crowding_distance)
            for s in sorted_front:
                if len(winners) < self.pop_size // 2:
                    winners.append(s)
                else:
                    losers.append(s)
        return winners, losers

    def _local_evolution(self, winners, losers):
        """Competitive learning: losers learn from winners — Eq.(26-27)."""
        new_losers = []
        for loser in losers:
            # Find closest winner by angular distance
            best_winner = winners[0]
            min_angle = np.inf
            l_obj = loser.objectives / (np.linalg.norm(loser.objectives) + 1e-10)
            for winner in winners:
                w_obj = winner.objectives / (np.linalg.norm(winner.objectives) + 1e-10)
                angle = np.arccos(np.clip(np.dot(l_obj, w_obj), -1, 1))
                if angle < min_angle:
                    min_angle = angle
                    best_winner = winner

            # Update loser by learning from winner
            new_loser = self._crossover(loser, best_winner)
            # Add small perturbation
            new_loser = self._mutate(new_loser, rate=0.15)
            self.evaluator.evaluate(new_loser)
            new_losers.append(new_loser)

        return new_losers

    def _global_coevolution(self, all_winners):
        """Knowledge transfer between subpopulations via crossover."""
        updated_winners = []
        for i, winners_i in enumerate(all_winners):
            # Get nondominated solutions from other subpopulations
            external = []
            for j, winners_j in enumerate(all_winners):
                if j != i:
                    external.extend(winners_j)

            if not external:
                updated_winners.append(winners_i)
                continue

            # Extract nondominated from external
            nd_external = self._get_nondominated(external)

            new_winners = []
            for w in winners_i:
                if nd_external:
                    partner = self.rng.choice(nd_external)
                    new_w = self._crossover(w, partner)
                    new_w = self._mutate(new_w, rate=0.1)
                    self.evaluator.evaluate(new_w)
                    # Keep better one
                    if self._dominates(new_w.objectives, w.objectives):
                        new_winners.append(new_w)
                    else:
                        new_winners.append(w)
                else:
                    new_winners.append(w)

            updated_winners.append(new_winners)

        return updated_winners

    def _get_nondominated(self, pop):
        """Get nondominated solutions from a population."""
        nd = []
        for p in pop:
            dominated = False
            for q in pop:
                if p is not q and self._dominates(q.objectives, p.objectives):
                    dominated = True
                    break
            if not dominated:
                nd.append(p)
        return nd

    def _crossover(self, parent1, parent2):
        """Crossover between two solutions."""
        child = Solution(self.env)
        child.x = {}
        child.y = {}
        child.f_alloc = {}
        child.P_tx = {}
        child.B_alloc = {}

        rng = self.rng

        # Offloading decisions: uniform crossover
        for key in parent1.x:
            child.x[key] = parent1.x[key] if rng.random() < 0.5 else parent2.x[key]

        # Service caching: uniform crossover
        for key in parent1.y:
            child.y[key] = parent1.y[key] if rng.random() < 0.5 else parent2.y[key]

        # Fix caching: ensure max_storage per server
        R = self.cfg.num_mec_servers
        for s in range(R):
            cached = [k for k in range(self.cfg.num_services) if child.y.get((s, k), 0) == 1]
            if len(cached) > self.cfg.max_storage:
                keep = rng.choice(cached, size=self.cfg.max_storage, replace=False)
                for k in cached:
                    child.y[(s, k)] = 1 if k in keep else 0
            elif len(cached) < self.cfg.max_storage:
                uncached = [k for k in range(self.cfg.num_services) if child.y.get((s, k), 0) == 0]
                if uncached:
                    add = rng.choice(uncached, size=min(self.cfg.max_storage - len(cached), len(uncached)), replace=False)
                    for k in add:
                        child.y[(s, k)] = 1

        # Resource allocation: blend crossover (SBX-like)
        for key in parent1.f_alloc:
            alpha = rng.uniform(0.3, 0.7)
            child.f_alloc[key] = alpha * parent1.f_alloc.get(key, 0) + (1 - alpha) * parent2.f_alloc.get(key, 0)

        for key in parent1.P_tx:
            alpha = rng.uniform(0.3, 0.7)
            child.P_tx[key] = alpha * parent1.P_tx.get(key, 0) + (1 - alpha) * parent2.P_tx.get(key, 0)

        for key in parent1.B_alloc:
            alpha = rng.uniform(0.3, 0.7)
            child.B_alloc[key] = alpha * parent1.B_alloc.get(key, 0) + (1 - alpha) * parent2.B_alloc.get(key, 0)

        return child

    def _mutate(self, sol, rate=0.1):
        """Mutate solution with given rate."""
        rng = self.rng
        R = self.cfg.num_mec_servers

        # Mutate offloading decisions
        for key in sol.x:
            if rng.random() < rate:
                (v, k, i) = key
                s_choices = [0]
                for s in range(R):
                    if self.env.availability.get((v, s, self.evaluator.t), 0) == 1:
                        s_choices.append(s + 1)
                s_choices.append(R + 1)
                sol.x[key] = rng.choice(s_choices)

        # Mutate caching: swap one service
        if rng.random() < rate:
            s = rng.integers(0, R)
            cached = [k for k in range(self.cfg.num_services) if sol.y.get((s, k), 0) == 1]
            uncached = [k for k in range(self.cfg.num_services) if sol.y.get((s, k), 0) == 0]
            if cached and uncached:
                remove_k = rng.choice(cached)
                add_k = rng.choice(uncached)
                sol.y[(s, remove_k)] = 0
                sol.y[(s, add_k)] = 1

        # Mutate resource allocation
        for key in sol.f_alloc:
            if rng.random() < rate:
                sol.f_alloc[key] *= rng.uniform(0.7, 1.3)
                sol.f_alloc[key] = max(sol.f_alloc[key], 1e6)

        for key in sol.P_tx:
            if rng.random() < rate:
                sol.P_tx[key] *= rng.uniform(0.7, 1.3)
                sol.P_tx[key] = np.clip(sol.P_tx[key], 0.01, self.cfg.P_max)

        for key in sol.B_alloc:
            if rng.random() < rate:
                sol.B_alloc[key] *= rng.uniform(0.7, 1.3)
                sol.B_alloc[key] = np.clip(sol.B_alloc[key], 1e5, self.cfg.B_vehicle_edge)

        return sol

    def _dynamic_feedback(self, subpopulations):
        """Dynamic Feedback Mechanism: diversity + memory + prediction."""
        new_pops = []
        for i, pop in enumerate(subpopulations):
            n = len(pop)

            # 1) Diversity-based: random reinitialization (1/3)
            n_div = n // 3
            div_sols = []
            for _ in range(n_div):
                sol = Solution(self.env)
                sol.random_initialize(self.rng)
                self.evaluator.evaluate(sol)
                div_sols.append(sol)

            # 2) Memory-based: reuse historical best (1/3)
            n_mem = n // 3
            mem_sols = []
            if self.history:
                hist_sorted = sorted(self.history, key=lambda s: np.sum(s.objectives))
                for j in range(min(n_mem, len(hist_sorted))):
                    sol = self._crossover(hist_sorted[j], self.rng.choice(pop))
                    sol = self._mutate(sol, rate=0.2)
                    self.evaluator.evaluate(sol)
                    mem_sols.append(sol)
            else:
                for _ in range(n_mem):
                    sol = Solution(self.env)
                    sol.random_initialize(self.rng)
                    self.evaluator.evaluate(sol)
                    mem_sols.append(sol)

            # 3) Prediction-based: Bayesian-guided (1/3) — simplified
            n_pre = n - n_div - n_mem
            pre_sols = []
            if self.history:
                # Simple prediction: bias toward patterns from historical nondominated
                nd_hist = self._get_nondominated(self.history[:min(50, len(self.history))])
                for _ in range(n_pre):
                    if nd_hist:
                        parent = self.rng.choice(nd_hist)
                        sol = self._crossover(parent, self.rng.choice(pop))
                    else:
                        sol = Solution(self.env)
                        sol.random_initialize(self.rng)
                    sol = self._mutate(sol, rate=0.25)
                    self.evaluator.evaluate(sol)
                    pre_sols.append(sol)
            else:
                for _ in range(n_pre):
                    sol = Solution(self.env)
                    sol.random_initialize(self.rng)
                    self.evaluator.evaluate(sol)
                    pre_sols.append(sol)

            new_pop = div_sols + mem_sols + pre_sols
            new_pops.append(new_pop)

        return new_pops

    def run(self, verbose=True):
        """Run the DCMOA optimization."""
        if verbose:
            print("=" * 70)
            print("  DCMOA: Dynamic Coevolutionary Multi-Objective Optimization")
            print("=" * 70)

        # Initialize subpopulations
        subpopulations = [self._init_subpopulation() for _ in range(self.num_subpops)]

        convergence_history = []

        for gen in range(self.max_gen):
            gen_start = time.time()
            all_winners = []

            for i, sp in enumerate(subpopulations):
                indices = self.subproblem_indices[i]

                # Local evolution: divide into winners/losers
                winners, losers = self._divide_winners_losers(sp, indices)

                # Losers learn from winners
                new_losers = self._local_evolution(winners, losers)

                # Update subpopulation
                subpopulations[i] = winners + new_losers
                all_winners.append(winners)

            # Global coevolution
            all_winners = self._global_coevolution(all_winners)

            # Update subpopulations with coevolved winners
            for i in range(self.num_subpops):
                current_ids = {id(s) for s in subpopulations[i]}
                for j, w in enumerate(all_winners[i]):
                    if j < len(subpopulations[i]):
                        subpopulations[i][j] = w

            # Save history
            all_solutions = [s for sp in subpopulations for s in sp]
            self.history.extend(all_solutions)
            # Keep history manageable
            if len(self.history) > 500:
                nd = self._get_nondominated(self.history)
                self.history = nd[:300]

            # Dynamic feedback every 25 generations
            if gen > 0 and gen % 25 == 0:
                subpopulations = self._dynamic_feedback(subpopulations)

            # Record convergence
            all_objs = np.array([s.objectives for s in all_solutions if s.objectives is not None])
            if len(all_objs) > 0:
                convergence_history.append({
                    'gen': gen,
                    'min_energy': np.min(all_objs[:, 0]),
                    'min_delay': np.min(all_objs[:, 1]),
                    'min_load': np.min(all_objs[:, 2]),
                    'min_risk': np.min(all_objs[:, 3]),
                    'mean_violations': np.mean([s.constraint_violations for s in all_solutions]),
                })

            if verbose and (gen % 20 == 0 or gen == self.max_gen - 1):
                best_e = np.min(all_objs[:, 0]) if len(all_objs) > 0 else 0
                best_d = np.min(all_objs[:, 1]) if len(all_objs) > 0 else 0
                best_l = np.min(all_objs[:, 2]) if len(all_objs) > 0 else 0
                best_r = np.min(all_objs[:, 3]) if len(all_objs) > 0 else 0
                elapsed = time.time() - gen_start
                print(f"  Gen {gen:4d} | E={best_e:.4e} D={best_d:.4e} "
                      f"L={best_l:.4e} R={best_r:.4e} | {elapsed:.1f}s")

        # Collect final Pareto front from all subpopulations
        all_solutions = [s for sp in subpopulations for s in sp]
        pareto_front = self._get_nondominated(all_solutions)

        if verbose:
            print(f"\n  Final Pareto Front size: {len(pareto_front)}")

        return pareto_front, convergence_history


# =============================================================================
# 6. BASELINE ALGORITHMS FOR COMPARISON
# =============================================================================
class BaselineAlgorithm:
    """Simple baseline algorithms for comparison."""

    def __init__(self, env, evaluator):
        self.env = env
        self.cfg = env.config
        self.evaluator = evaluator
        self.rng = np.random.default_rng(123)

    def random_search(self, pop_size=80, max_gen=100):
        """Random search baseline."""
        best = None
        history = []
        for gen in range(max_gen):
            pop = []
            for _ in range(pop_size):
                sol = Solution(self.env)
                sol.random_initialize(self.rng)
                self.evaluator.evaluate(sol)
                pop.append(sol)
            objs = np.array([s.objectives for s in pop])
            history.append({
                'gen': gen,
                'min_energy': np.min(objs[:, 0]),
                'min_delay': np.min(objs[:, 1]),
                'min_load': np.min(objs[:, 2]),
                'min_risk': np.min(objs[:, 3]),
            })
            nd = []
            for s in pop:
                dominated = False
                for q in pop:
                    if s is not q and np.all(q.objectives <= s.objectives) and np.any(q.objectives < s.objectives):
                        dominated = True
                        break
                if not dominated:
                    nd.append(s)
            if best is None or len(nd) > 0:
                best = nd
        return best, history

    def nearest_edge_baseline(self):
        """NEBS: Offload to nearest edge server, greedy caching."""
        sol = Solution(self.env)
        R = self.cfg.num_mec_servers
        sol.x = {}
        sol.y = {}
        sol.f_alloc = {}
        sol.P_tx = {}
        sol.B_alloc = {}

        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                # Find nearest available server
                best_s = 0
                min_dist = np.inf
                for s in range(R):
                    dist = np.linalg.norm(
                        self.env.vehicle_positions[0][v] - self.env.server_positions[s]
                    )
                    if dist < min_dist and self.env.availability.get((v, s, 0), 0) == 1:
                        min_dist = dist
                        best_s = s + 1
                sol.x[(v, k, i)] = best_s if best_s > 0 else 0

        # Greedy caching: most common service types
        service_counts = defaultdict(int)
        for (v, k), dag in self.env.vehicle_tasks.items():
            service_counts[dag.service_type] += 1
        top_services = sorted(service_counts, key=service_counts.get, reverse=True)

        for s in range(R):
            for k in range(self.cfg.num_services):
                sol.y[(s, k)] = 0
            for idx, k in enumerate(top_services[:self.cfg.max_storage]):
                sol.y[(s, k)] = 1

        # Default resource allocation
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                s = sol.x[(v, k, i)]
                if 1 <= s <= R:
                    sol.f_alloc[(v, k, i)] = self.cfg.F_edge * 1e9 * 0.05
                elif s == 0:
                    sol.f_alloc[(v, k, i)] = self.cfg.F_local * 1e9
                else:
                    sol.f_alloc[(v, k, i)] = self.cfg.F_cloud * 1e9

        for v in range(self.cfg.num_vehicles):
            for s in range(R):
                sol.P_tx[(v, s)] = 0.5
                sol.B_alloc[(v, s)] = self.cfg.B_vehicle_edge / self.cfg.num_vehicles

        self.evaluator.evaluate(sol)
        return sol


# =============================================================================
# 7. RESULTS ANALYSIS & VISUALIZATION
# =============================================================================
class ResultsAnalyzer:
    """Comprehensive analysis and visualization of optimization results."""

    def __init__(self, output_dir=OUTPUT_DIR):
        self.output_dir = output_dir

    def analyze_pareto_front(self, pareto_front, label="DCMOA"):
        """Analyze Pareto front solutions."""
        if not pareto_front:
            print("  [WARN] Empty Pareto front!")
            return {}

        objs = np.array([s.objectives for s in pareto_front])
        violations = np.array([s.constraint_violations for s in pareto_front])

        stats = {
            'size': len(pareto_front),
            'energy': {'min': np.min(objs[:, 0]), 'max': np.max(objs[:, 0]),
                       'mean': np.mean(objs[:, 0]), 'std': np.std(objs[:, 0])},
            'delay': {'min': np.min(objs[:, 1]), 'max': np.max(objs[:, 1]),
                      'mean': np.mean(objs[:, 1]), 'std': np.std(objs[:, 1])},
            'load_balance': {'min': np.min(objs[:, 2]), 'max': np.max(objs[:, 2]),
                             'mean': np.mean(objs[:, 2]), 'std': np.std(objs[:, 2])},
            'reliability': {'min': np.min(objs[:, 3]), 'max': np.max(objs[:, 3]),
                            'mean': np.mean(objs[:, 3]), 'std': np.std(objs[:, 3])},
            'feasible_ratio': np.mean(violations == 0) * 100,
            'mean_violation': np.mean(violations),
        }

        print(f"\n  {'='*60}")
        print(f"  Pareto Front Analysis ({label})")
        print(f"  {'='*60}")
        print(f"  Front size: {stats['size']}")
        print(f"  Feasible solutions: {stats['feasible_ratio']:.1f}%")
        for name in ['energy', 'delay', 'load_balance', 'reliability']:
            s = stats[name]
            print(f"  {name:>15s}: min={s['min']:.4e}  max={s['max']:.4e}  "
                  f"mean={s['mean']:.4e}  std={s['std']:.4e}")

        return stats

    def plot_convergence(self, history, label="DCMOA", filename=None):
        """Plot convergence curves for all objectives."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        gens = [h['gen'] for h in history]
        titles = ['Energy Consumption', 'Delay', 'Load Balance', 'Reliability Risk']
        keys = ['min_energy', 'min_delay', 'min_load', 'min_risk']
        colors_list = ['#562fcb', '#e74c3c', '#3dc782', '#f39c12']

        for idx, (ax, title, key, clr) in enumerate(zip(axes.flat, titles, keys, colors_list)):
            vals = [h[key] for h in history]
            ax.plot(gens, vals, color=clr, linewidth=1.5)
            ax.fill_between(gens, vals, alpha=0.1, color=clr)
            ax.set_xlabel('Generation')
            ax.set_ylabel(title)
            ax.set_title(f'{title} Convergence', fontweight='bold')
            ax.grid(True, alpha=0.3)

        plt.suptitle(f'Convergence Curves - {label}', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        if filename is None:
            filename = f'convergence_{label}.png'
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [SAVED] {path}")
        return path

    def plot_pareto_3d(self, pareto_front, label="DCMOA", filename=None):
        """Plot 3D Pareto front (Energy, Delay, Reliability)."""
        objs = np.array([s.objectives for s in pareto_front])

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Color by load balance
        scatter = ax.scatter(objs[:, 0], objs[:, 1], objs[:, 3],
                           c=objs[:, 2], cmap='viridis', s=40, alpha=0.7)
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.6)
        cbar.set_label('Load Balance')

        ax.set_xlabel('Energy Consumption')
        ax.set_ylabel('Delay')
        ax.set_zlabel('Reliability Risk')
        ax.set_title(f'3D Pareto Front - {label}', fontweight='bold')

        if filename is None:
            filename = f'pareto_3d_{label}.png'
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [SAVED] {path}")
        return path

    def plot_objective_pairs(self, pareto_front, label="DCMOA", filename=None):
        """Plot all pairwise objective scatter plots."""
        objs = np.array([s.objectives for s in pareto_front])
        names = ['Energy', 'Delay', 'Load Balance', 'Reliability']

        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        pairs = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
        colors_list = ['#562fcb', '#3dc782', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']

        for ax, (i, j), clr in zip(axes.flat, pairs, colors_list):
            ax.scatter(objs[:, i], objs[:, j], c=clr, s=20, alpha=0.6, edgecolors='white', linewidth=0.3)
            ax.set_xlabel(names[i], fontsize=9)
            ax.set_ylabel(names[j], fontsize=9)
            ax.set_title(f'{names[i]} vs {names[j]}', fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.2)

        plt.suptitle(f'Pairwise Objective Trade-offs - {label}', fontsize=13, fontweight='bold')
        plt.tight_layout()
        if filename is None:
            filename = f'objective_pairs_{label}.png'
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [SAVED] {path}")
        return path

    def plot_objective_distributions(self, pareto_front, label="DCMOA", filename=None):
        """Plot histogram/distribution of each objective."""
        objs = np.array([s.objectives for s in pareto_front])
        names = ['Energy Consumption', 'Delay', 'Load Balance', 'Reliability Risk']
        colors_list = ['#562fcb', '#e74c3c', '#3dc782', '#f39c12']

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, idx, name, clr in zip(axes.flat, range(4), names, colors_list):
            ax.hist(objs[:, idx], bins=20, color=clr, alpha=0.7, edgecolor='white')
            ax.axvline(np.mean(objs[:, idx]), color='black', linestyle='--', label=f'Mean={np.mean(objs[:, idx]):.2e}')
            ax.set_xlabel(name)
            ax.set_ylabel('Count')
            ax.set_title(f'{name} Distribution', fontweight='bold')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.2)

        plt.suptitle(f'Objective Distributions - {label}', fontsize=13, fontweight='bold')
        plt.tight_layout()
        if filename is None:
            filename = f'distributions_{label}.png'
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [SAVED] {path}")
        return path

    def plot_comparison_bars(self, results_dict, filename='comparison_bars.png'):
        """Bar chart comparing algorithms across objectives."""
        algorithms = list(results_dict.keys())
        metrics = ['Energy', 'Delay', 'Load Balance', 'Reliability']
        obj_indices = [0, 1, 2, 3]

        fig, axes = plt.subplots(1, 4, figsize=(16, 5))
        colors_list = ['#562fcb', '#3dc782', '#e74c3c', '#f39c12', '#9b59b6']

        for ax, metric, idx in zip(axes, metrics, obj_indices):
            vals = []
            for alg in algorithms:
                objs = results_dict[alg]['objectives']
                vals.append(np.min(objs[:, idx]))

            bars = ax.bar(algorithms, vals, color=colors_list[:len(algorithms)], alpha=0.8, edgecolor='white')
            ax.set_ylabel(metric, fontsize=10)
            ax.set_title(metric, fontweight='bold')
            ax.grid(True, alpha=0.2, axis='y')
            # Add value labels
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                       f'{v:.2e}', ha='center', va='bottom', fontsize=7)
            ax.tick_params(axis='x', rotation=30, labelsize=8)

        plt.suptitle('Algorithm Comparison (Best Objective Values)', fontsize=13, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [SAVED] {path}")
        return path

    def plot_offloading_distribution(self, pareto_front, env, label="DCMOA", filename=None):
        """Analyze offloading decisions distribution."""
        # Use the solution with best trade-off (closest to ideal)
        objs = np.array([s.objectives for s in pareto_front])
        # Normalize
        mins = np.min(objs, axis=0)
        maxs = np.max(objs, axis=0)
        ranges = maxs - mins + 1e-20
        norm_objs = (objs - mins) / ranges
        # Choose solution closest to ideal (0,0,0,0)
        best_idx = np.argmin(np.sum(norm_objs, axis=1))
        best_sol = pareto_front[best_idx]

        R = env.config.num_mec_servers
        counts = {'Local': 0, 'Edge': 0, 'Cloud': 0}
        for key, s in best_sol.x.items():
            if s == 0:
                counts['Local'] += 1
            elif 1 <= s <= R:
                counts['Edge'] += 1
            else:
                counts['Cloud'] += 1

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Pie chart
        labels = list(counts.keys())
        sizes = list(counts.values())
        colors_pie = ['#562fcb', '#3dc782', '#f39c12']
        ax1.pie(sizes, labels=labels, colors=colors_pie, autopct='%1.1f%%',
               startangle=90, textprops={'fontsize': 11})
        ax1.set_title('Offloading Decision Distribution', fontweight='bold')

        # Per-server load
        server_loads = np.zeros(R)
        for key, s in best_sol.x.items():
            if 1 <= s <= R:
                server_loads[s-1] += 1
        ax2.bar(range(1, R+1), server_loads, color='#3dc782', alpha=0.8, edgecolor='white')
        ax2.set_xlabel('MEC Server')
        ax2.set_ylabel('Number of Subtasks')
        ax2.set_title('Per-Server Task Distribution', fontweight='bold')
        ax2.grid(True, alpha=0.2, axis='y')
        mean_load = np.mean(server_loads)
        ax2.axhline(mean_load, color='red', linestyle='--', label=f'Mean={mean_load:.1f}')
        ax2.legend()

        plt.suptitle(f'Task Offloading Analysis - {label}', fontsize=13, fontweight='bold')
        plt.tight_layout()
        if filename is None:
            filename = f'offloading_analysis_{label}.png'
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [SAVED] {path}")
        return path, best_sol

    def generate_summary_table(self, all_results):
        """Generate summary comparison table."""
        print("\n" + "=" * 90)
        print("  COMPLETE RESULTS SUMMARY TABLE")
        print("=" * 90)
        header = f"  {'Algorithm':<20s} | {'Best Energy':<14s} | {'Best Delay':<14s} | {'Best Load Bal':<14s} | {'Best Reliab':<14s} | {'Pareto Size':<12s}"
        print(header)
        print("  " + "-" * 88)

        for alg, data in all_results.items():
            objs = data['objectives']
            print(f"  {alg:<20s} | {np.min(objs[:,0]):<14.4e} | {np.min(objs[:,1]):<14.4e} | "
                  f"{np.min(objs[:,2]):<14.4e} | {np.min(objs[:,3]):<14.4e} | {len(objs):<12d}")

        print("=" * 90)


# =============================================================================
# 8. MAIN EXECUTION
# =============================================================================
def main():
    print("\n" + "=" * 70)
    print("  VEC CO-SC MANY-OBJECTIVE OPTIMIZATION MODEL")
    print("  Minimize: Energy | Delay | Load Balance | Reliability Risk")
    print("=" * 70 + "\n")

    # ── Step 1: Setup ──
    config = VECSystemConfig(
        num_vehicles=20,
        num_mec_servers=6,
        num_services=8,
        max_storage_per_server=3,
        num_time_slots=10
    )

    print("[1/6] Generating VEC environment...")
    env = VECEnvironment(config, seed=42)

    # ── Step 2: Run DCMOA ──
    print("\n[2/6] Running DCMOA optimization...")
    dcmoa = DCMOA(env, pop_size=20, max_gen=80, num_subpopulations=4, time_slot=0)
    pareto_dcmoa, conv_dcmoa = dcmoa.run(verbose=True)

    # ── Step 3: Run Baselines ──
    print("\n[3/6] Running baseline algorithms...")
    evaluator = ObjectiveEvaluator(env, time_slot=0)
    baseline = BaselineAlgorithm(env, evaluator)

    print("  Running Random Search...")
    rs_front, rs_conv = baseline.random_search(pop_size=80, max_gen=80)

    print("  Running NEBS (Nearest Edge Baseline)...")
    nebs_sol = baseline.nearest_edge_baseline()

    # ── Step 4: Analyze Results ──
    print("\n[4/6] Analyzing results...")
    analyzer = ResultsAnalyzer()

    dcmoa_stats = analyzer.analyze_pareto_front(pareto_dcmoa, "DCMOA")

    # Collect objectives for comparison
    all_results = {}

    if pareto_dcmoa:
        dcmoa_objs = np.array([s.objectives for s in pareto_dcmoa])
        all_results['DCMOA'] = {'objectives': dcmoa_objs}

    if rs_front:
        rs_objs = np.array([s.objectives for s in rs_front])
        all_results['Random Search'] = {'objectives': rs_objs}

    all_results['NEBS'] = {'objectives': np.array([nebs_sol.objectives])}

    # ── Step 5: Generate All Plots ──
    print("\n[5/6] Generating visualizations...")

    # Convergence
    if conv_dcmoa:
        analyzer.plot_convergence(conv_dcmoa, "DCMOA")

    # 3D Pareto front
    if pareto_dcmoa:
        analyzer.plot_pareto_3d(pareto_dcmoa, "DCMOA")

    # Pairwise objectives
    if pareto_dcmoa:
        analyzer.plot_objective_pairs(pareto_dcmoa, "DCMOA")

    # Distributions
    if pareto_dcmoa:
        analyzer.plot_objective_distributions(pareto_dcmoa, "DCMOA")

    # Comparison bars
    if len(all_results) > 1:
        analyzer.plot_comparison_bars(all_results)

    # Offloading analysis
    best_sol = None
    if pareto_dcmoa:
        _, best_sol = analyzer.plot_offloading_distribution(pareto_dcmoa, env, "DCMOA")

    # ── Step 6: Summary ──
    print("\n[6/6] Generating final summary...")
    analyzer.generate_summary_table(all_results)

    # Save numerical results
    results_file = os.path.join(OUTPUT_DIR, 'vec_results_summary.txt')
    with open(results_file, 'w') as f:
        f.write("VEC CO-SC Many-Objective Optimization Results\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"System Config: V={config.num_vehicles}, R={config.num_mec_servers}, "
                f"K={config.num_services}\n")
        f.write(f"Total subtasks: {env.total_subtasks}\n")
        f.write(f"DCMOA Pareto Front size: {len(pareto_dcmoa)}\n\n")

        if pareto_dcmoa:
            objs = np.array([s.objectives for s in pareto_dcmoa])
            f.write("Best Objective Values (DCMOA):\n")
            f.write(f"  Energy:       {np.min(objs[:,0]):.6e}\n")
            f.write(f"  Delay:        {np.min(objs[:,1]):.6e}\n")
            f.write(f"  Load Balance: {np.min(objs[:,2]):.6e}\n")
            f.write(f"  Reliability:  {np.min(objs[:,3]):.6e}\n\n")

            f.write("Objective Statistics (DCMOA Pareto Front):\n")
            for idx, name in enumerate(['Energy', 'Delay', 'Load Balance', 'Reliability']):
                f.write(f"  {name}:\n")
                f.write(f"    Min:  {np.min(objs[:,idx]):.6e}\n")
                f.write(f"    Max:  {np.max(objs[:,idx]):.6e}\n")
                f.write(f"    Mean: {np.mean(objs[:,idx]):.6e}\n")
                f.write(f"    Std:  {np.std(objs[:,idx]):.6e}\n")

        if best_sol:
            f.write("\n\nBest Trade-off Solution Offloading Decisions:\n")
            R = config.num_mec_servers
            local_count = sum(1 for s in best_sol.x.values() if s == 0)
            edge_count = sum(1 for s in best_sol.x.values() if 1 <= s <= R)
            cloud_count = sum(1 for s in best_sol.x.values() if s > R)
            total = len(best_sol.x)
            f.write(f"  Local:  {local_count} ({local_count/total*100:.1f}%)\n")
            f.write(f"  Edge:   {edge_count} ({edge_count/total*100:.1f}%)\n")
            f.write(f"  Cloud:  {cloud_count} ({cloud_count/total*100:.1f}%)\n")

    print(f"\n  Results saved to: {results_file}")
    print(f"  Plots saved to: {OUTPUT_DIR}/")
    print("\n" + "=" * 70)
    print("  OPTIMIZATION COMPLETE")
    print("=" * 70)

    return pareto_dcmoa, all_results


if __name__ == '__main__':
    pareto, results = main()
