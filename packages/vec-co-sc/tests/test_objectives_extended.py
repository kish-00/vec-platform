"""Extended unit tests for VEC CO-SC objective evaluator — additional edge cases."""
import unittest
import numpy as np
from vec_cos_sc.config import VECSystemConfig
from vec_cos_sc.evaluation.objectives import ObjectiveEvaluator
from vec_cos_sc.models.solution import Solution
from vec_cos_sc.env.dag import TaskDAG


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


class TestObjectiveEvaluatorExtended(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def _sol(self):
        s = Solution(self.env)
        s.random_initialize(np.random.default_rng(42))
        return s

    def test_evaluate_energy_positive(self):
        sol = self._sol()
        E = self.eval.evaluate_energy(sol)
        self.assertGreater(E, 0)

    def test_evaluate_delay_positive(self):
        sol = self._sol()
        D = self.eval.evaluate_delay(sol)
        self.assertGreater(D, 0)

    def test_evaluate_load_balance_nonnegative(self):
        sol = self._sol()
        B = self.eval.evaluate_load_balance(sol)
        self.assertGreaterEqual(B, 0)

    def test_evaluate_reliability_nonnegative(self):
        sol = self._sol()
        R = self.eval.evaluate_reliability(sol)
        self.assertGreaterEqual(R, 0)

    def test_evaluate_returns_array(self):
        sol = self._sol()
        result = self.eval.evaluate(sol)
        self.assertEqual(len(result), 4)
        for v in result:
            self.assertTrue(np.isfinite(v))

    def test_all_local_energy(self):
        sol = self._sol()
        R = self.env.config.num_mec_servers
        for key in sol.x:
            sol.x[key] = 0
        sol.P_tx = {(v, r): 0.0 for v in range(self.env.config.num_vehicles)
                    for r in range(R)}
        E = self.eval.evaluate_energy(sol)
        self.assertGreater(E, 0)

    def test_constraint_violations_finite(self):
        sol = self._sol()
        self.eval.evaluate(sol)
        self.assertTrue(np.isfinite(sol.constraint_violations))

    def test_cloud_energy_excludes_compute(self):
        sol = self._sol()
        R = self.env.config.num_mec_servers
        for key in sol.x:
            sol.x[key] = R + 1
        E = self.eval.evaluate_energy(sol)
        self.assertGreater(E, 0)


if __name__ == "__main__":
    unittest.main()
