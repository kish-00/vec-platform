"""Unit tests for VEC CO-SC model classes."""
import unittest
import numpy as np
from vec_cos_sc.config import VECSystemConfig
from vec_cos_sc.models.solution import Solution
from vec_cos_sc.env.dag import TaskDAG
from vec_cos_sc.env.vec_env import VECEnvironment


class TestSolution(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.cfg = VECSystemConfig(
            num_vehicles=5, num_mec_servers=3,
            rsu_positions=[(0, 0), (100, 100), (200, 200)]
        )
        self.env = VECEnvironment(config=self.cfg, rng=self.rng)

    def test_random_init_shape(self):
        sol = Solution(self.env)
        sol.random_initialize(self.rng)
        self.assertIsInstance(sol, Solution)
        self.assertTrue(len(sol.x) > 0)

    def test_clone_is_independent(self):
        sol = Solution(self.env)
        sol.random_initialize(self.rng)
        clone = sol.clone()
        some_key = list(sol.x.keys())[0]
        clone.x[some_key] = 99
        self.assertNotEqual(sol.x[some_key], clone.x[some_key])

    def test_random_initialize_populates_x(self):
        sol = Solution(self.env)
        sol.random_initialize(self.rng)
        self.assertTrue(len(sol.x) > 0)

    def test_random_initialize_valid_range(self):
        sol = Solution(self.env)
        sol.random_initialize(self.rng)
        R = self.cfg.num_mec_servers
        for key, val in sol.x.items():
            self.assertGreaterEqual(val, 0)
            self.assertLessEqual(val, R + 1)


class TestTaskDAG(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_init_with_params(self):
        dag = TaskDAG(num_subtasks=6, vehicle_id=0, task_id=0,
                      service_type=1, rng=self.rng)
        self.assertEqual(dag.num_subtasks, 6)
        self.assertEqual(dag.vehicle_id, 0)
        self.assertEqual(dag.task_id, 0)
        self.assertEqual(dag.service_type, 1)

    def test_subtask_data_shape(self):
        dag = TaskDAG(num_subtasks=4, vehicle_id=0, task_id=0,
                      service_type=0, rng=self.rng)
        self.assertEqual(len(dag.subtask_data), 4)
        self.assertEqual(len(dag.subtask_cpu_cycles), 4)

    def test_topological_order_preserves_deps(self):
        dag = TaskDAG(num_subtasks=10, vehicle_id=0, task_id=0,
                      service_type=0, rng=self.rng)
        order = dag.topological_order()
        self.assertEqual(len(order), 10)
        pos = {t: i for i, t in enumerate(order)}
        for u, v in dag.precedence:
            self.assertGreater(pos[v], pos[u],
                               f"Task {v} should come after {u}")

    def test_single_subtask(self):
        dag = TaskDAG(num_subtasks=1, vehicle_id=0, task_id=0,
                      service_type=0, rng=self.rng)
        self.assertEqual(dag.num_subtasks, 1)
        self.assertEqual(len(dag.precedence), 0)


class TestVECEnvironment(unittest.TestCase):
    def setUp(self):
        self.cfg = VECSystemConfig(
            num_vehicles=5, num_mec_servers=3,
            rsu_positions=[(0, 0), (100, 100), (200, 200)]
        )
        self.rng = np.random.default_rng(42)
        self.env = VECEnvironment(config=self.cfg, rng=self.rng)

    def test_vehicle_positions_shape(self):
        self.assertEqual(self.env.vehicle_positions.shape, (5, 2))

    def test_F_edge_max_shape(self):
        self.assertEqual(len(self.env.F_edge_max), 3)

    def test_B_max_per_server_shape(self):
        self.assertEqual(len(self.env.B_max_per_server), 3)

    def test_total_subtasks_positive(self):
        self.assertGreater(self.env.total_subtasks, 0)

    def test_vehicle_tasks_is_dict(self):
        self.assertIsInstance(self.env.vehicle_tasks, dict)


if __name__ == "__main__":
    unittest.main()
