"""Unit tests for VEC CO-SC objective functions."""
import unittest
import numpy as np
from vec_cos_sc.config import VECSystemConfig
from vec_cos_sc.evaluation.objectives import ObjectiveEvaluator
from vec_cos_sc.models.solution import Solution


class DummyDAG:
    def __init__(self, num_subtasks, data, cpu_cycles, service_type=0):
        self.num_subtasks = num_subtasks
        self.subtask_data = data
        self.subtask_cpu_cycles = cpu_cycles
        self.service_type = service_type
        self.precedence = [(i - 1, i) for i in range(1, num_subtasks)]

    def topological_order(self):
        return list(range(self.num_subtasks))


class DummyEnv:
    def __init__(self):
        self.config = VECSystemConfig(
            num_vehicles=2,
            num_mec_servers=2,
            rsu_positions=[(200.0, 200.0), (500.0, 200.0)],
            num_services=2,
            max_storage_per_server=1,
            area_size=(500.0, 500.0),
        )
        self.vehicle_positions = np.array([[100, 100], [400, 400]], dtype=float)
        self.F_edge_max = self.config.F_edge * 1e9 * np.array([1.0, 1.0])
        self.B_max_per_server = np.full(2, self.config.B_vehicle_edge)
        self.availability = {
            (0, 0, 0): 1, (0, 1, 0): 1,
            (1, 0, 0): 1, (1, 1, 0): 0,
        }
        data_0 = np.array([100e3, 150e3, 200e3])
        cpb_0 = np.array([50e6, 50e6, 50e6])
        data_1 = np.array([80e3, 120e3])
        cpb_1 = np.array([60e6, 60e6])
        self.vehicle_tasks = {
            (0, 0): DummyDAG(3, data_0, data_0 * cpb_0, service_type=0),
            (1, 0): DummyDAG(2, data_1, data_1 * cpb_1, service_type=1),
        }
        self.total_subtasks = 5
        self.total_tasks = 2

    def _init_solution(self, sol):
        sol.random_initialize(np.random.default_rng(42))


class TestEnergyModel(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def _sol(self):
        s = Solution(self.env)
        self.env._init_solution(s)
        return s

    def test_cloud_no_compute_charge(self):
        """Cloud energy must NOT include data-center compute (E_cmp)."""
        R = self.env.config.num_mec_servers
        sol = self._sol()
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                sol.x[(v, k, i)] = R + 1
        E = self.eval.evaluate_energy(sol)
        kappa = self.env.config.kappa
        F_c = self.env.config.F_cloud * 1e9
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                C = dag.subtask_cpu_cycles[i]
                E_cmp = kappa * F_c * F_c * C
                self.assertLess(E, E_cmp * 0.5,
                    "Cloud energy should not include data-center compute")

    def test_local_energy_positive(self):
        sol = self._sol()
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                sol.x[(v, k, i)] = 0
        self.assertGreater(self.eval.evaluate_energy(sol), 0)

    def test_edge_energy_positive(self):
        sol = self._sol()
        cfg = self.env.config
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                sol.x[(v, k, i)] = 1
                sol.f_alloc[(v, k, i)] = cfg.F_edge * 1e9 * 0.1
        self.assertGreater(self.eval.evaluate_energy(sol), 0)


class TestDelay(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def test_delay_positive(self):
        sol = Solution(self.env)
        self.env._init_solution(sol)
        self.assertGreater(self.eval.evaluate_delay(sol), 0)


class TestLoadBalance(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def test_all_local_zero(self):
        sol = Solution(self.env)
        self.env._init_solution(sol)
        for (v, k), dag in self.env.vehicle_tasks.items():
            for i in range(dag.num_subtasks):
                sol.x[(v, k, i)] = 0
        self.assertEqual(self.eval.evaluate_load_balance(sol), 0.0)


class TestConstraints(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def test_overpower_violates(self):
        sol = Solution(self.env)
        self.env._init_solution(sol)
        for v in range(self.env.config.num_vehicles):
            for s in range(self.env.config.num_mec_servers):
                sol.P_tx[(v, s)] = self.env.config.P_max * 10
        self.assertGreater(self.eval.evaluate_constraints(sol), 0)


class TestFullEvaluator(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def test_4_objectives(self):
        sol = Solution(self.env)
        self.env._init_solution(sol)
        obj = self.eval.evaluate(sol)
        self.assertEqual(len(obj), 4)
        self.assertEqual(sol.objectives.shape, (4,))

    def test_all_finite(self):
        sol = Solution(self.env)
        self.env._init_solution(sol)
        for i, o in enumerate(self.eval.evaluate(sol)):
            self.assertTrue(np.isfinite(o), f"Obj {i} not finite: {o}")


if __name__ == "__main__":
    unittest.main()
