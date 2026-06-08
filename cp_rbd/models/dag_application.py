import numpy as np


class DAGApplication:
    """DAG-structured application with critical path computation.

    Each application is a DAG where nodes = subtasks, edges = dependencies.
    Supports random generation with controllable density and critical path analysis.
    """

    def __init__(self, num_subtasks: int, rng: np.random.Generator,
                 workload_range=(0.5, 5.0), data_range=(0.5, 10.0),
                 density: float = 0.4):
        self.num_subtasks = num_subtasks
        self.workload = rng.uniform(*workload_range, num_subtasks)  # Giga-cycles
        self.data_size = rng.uniform(*data_range, num_subtasks)     # MB
        self.rng = rng
        self.density = density

        # Generate DAG adjacency matrix
        self._generate_dag(rng)

        # Critical path properties (computed on demand)
        self._critical_path = None
        self._critical_path_length = None
        self._earliest_start = None
        self._earliest_finish = None
        self._latest_start = None
        self._latest_finish = None

    def _generate_dag(self, rng: np.random.Generator):
        """Generate a DAG with topological ordering."""
        N = self.num_subtasks
        self.adj_matrix = np.zeros((N, N), dtype=bool)
        self.adj_list = [[] for _ in range(N)]

        for j in range(1, N):
            for i in range(j):
                if rng.random() < self.density:
                    self.adj_matrix[i, j] = True
                    self.adj_list[i].append(j)

        # Ensure every node (except source) has at least one predecessor
        for j in range(1, N):
            if sum(self.adj_matrix[i, j] for i in range(j)) == 0:
                pred = int(rng.integers(0, j))
                self.adj_matrix[pred, j] = True
                self.adj_list[pred].append(j)

        # Identify source and sink nodes
        self.sources = [i for i in range(N)
                        if not any(self.adj_matrix[j, i] for j in range(N))]
        self.sinks = [i for i in range(N)
                      if not any(self.adj_matrix[i, j] for j in range(N))]

    def topological_order(self) -> list:
        return list(range(self.num_subtasks))

    def compute_critical_path(self, per_subtask_time: np.ndarray) -> tuple:
        """Compute critical path given per-subtask execution times.

        Args:
            per_subtask_time: array of shape (N,) with execution time for each subtask.

        Returns:
            critical_path: list of subtask indices on the critical path.
            critical_path_length: total time along critical path (makespan lower bound).
        """
        N = self.num_subtasks
        # Forward pass: earliest start/finish times
        EST = np.zeros(N)
        EFT = np.zeros(N)
        for j in range(N):
            if j == 0 or not any(self.adj_matrix[i, j] for i in range(j)):
                EST[j] = 0.0
            else:
                EST[j] = max(EFT[i] for i in range(j) if self.adj_matrix[i, j])
            EFT[j] = EST[j] + per_subtask_time[j]

        makespan = max(EFT)

        # Backward pass: latest start/finish times
        LST = np.full(N, makespan)
        LFT = np.full(N, makespan)
        for j in range(N - 1, -1, -1):
            if any(self.adj_matrix[j, i] for i in range(j + 1, N)):
                LFT[j] = min(LST[i] for i in range(j + 1, N)
                             if self.adj_matrix[j, i])
            else:
                LFT[j] = makespan
            LST[j] = LFT[j] - per_subtask_time[j]

        self._earliest_start = EST
        self._earliest_finish = EFT
        self._latest_start = LST
        self._latest_finish = LFT

        # Slack time
        slack = LST - EST

        # Critical path = nodes with zero slack (or minimum slack)
        min_slack = np.min(slack)
        critical = np.where(slack <= min_slack + 1e-6)[0].tolist()

        # Order critical path by topological order
        critical_path = sorted(critical)
        self._critical_path = critical_path
        self._critical_path_length = makespan
        self._slack = slack

        return critical_path, makespan

    def get_predecessors(self, j: int) -> list:
        return [i for i in range(self.num_subtasks) if self.adj_matrix[i, j]]

    def get_successors(self, i: int) -> list:
        return self.adj_list[i]
