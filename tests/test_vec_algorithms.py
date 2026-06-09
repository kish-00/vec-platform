"""Unit tests for VEC CO-SC algorithm classes."""
import unittest
import numpy as np
import torch
from vec_cos_sc.config import VECSystemConfig
from vec_cos_sc.evaluation.objectives import ObjectiveEvaluator
from vec_cos_sc.models.solution import Solution
from vec_cos_sc.env.dag import TaskDAG
from vec_cos_sc.env.vec_env import VECEnvironment
from vec_cos_sc.algorithms.base import AlgorithmBase, MultiAgentRLBase, Actor, RunningNormalizer
from vec_cos_sc.algorithms.nebs import NEBS
from vec_cos_sc.algorithms.random_search import RandomSearch
from vec_cos_sc.algorithms.dcmoa import DCMOA
from vec_cos_sc.algorithms.maddpg import MADDPG
from vec_cos_sc.algorithms.matd3 import MATD3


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
            num_vehicles=2, num_mec_servers=2,
            rsu_positions=[(200.0, 200.0), (500.0, 200.0)],
            num_services=2, max_storage_per_server=1,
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


class TestAlgorithmBase(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def test_abstract_cannot_instantiate(self):
        with self.assertRaises(TypeError):
            AlgorithmBase(self.env, self.eval)

    def test_nondominated_returns_list(self):
        sols = [Solution(self.env) for _ in range(5)]
        for s in sols:
            s.random_initialize(np.random.default_rng(42))
            self.eval.evaluate(s)
        # Use a concrete subclass
        rs = RandomSearch(self.env, self.eval, rng=np.random.default_rng(42))
        nd = rs._nondominated(sols)
        self.assertIsInstance(nd, list)

    def test_scalarize_population(self):
        rs = RandomSearch(self.env, self.eval, rng=np.random.default_rng(42))
        sols = [Solution(self.env) for _ in range(3)]
        for s in sols:
            s.random_initialize(np.random.default_rng(42))
            self.eval.evaluate(s)
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        ranked = rs._scalarize_population(sols, weights)
        self.assertEqual(len(ranked), 3)


class TestNEBS(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def test_run_returns_solutions(self):
        neb = NEBS(self.env, self.eval, rng=np.random.default_rng(42))
        sols, history = neb.run(verbose=False)
        self.assertIsInstance(sols, list)
        self.assertEqual(len(sols), 1)
        self.assertIsInstance(sols[0], Solution)

    def test_solution_objectives_finite(self):
        neb = NEBS(self.env, self.eval, rng=np.random.default_rng(42))
        sols, _ = neb.run(verbose=False)
        objs = sols[0].objectives
        for v in objs:
            self.assertTrue(np.isfinite(v))

    def test_name(self):
        neb = NEBS(self.env, self.eval, rng=np.random.default_rng(42))
        self.assertEqual(neb.name, "NEBS")


class TestRandomSearch(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def test_run_returns_pareto(self):
        rs = RandomSearch(self.env, self.eval, rng=np.random.default_rng(42),
                          pop_size=5, max_generations=3)
        sols, history = rs.run(verbose=False)
        self.assertIsInstance(sols, list)
        self.assertTrue(len(sols) > 0)

    def test_history_populated(self):
        rs = RandomSearch(self.env, self.eval, rng=np.random.default_rng(42),
                          pop_size=5, max_generations=3)
        rs.run(verbose=False)
        self.assertEqual(len(rs.history_convergence), 3)

    def test_name(self):
        rs = RandomSearch(self.env, self.eval, rng=np.random.default_rng(42))
        self.assertEqual(rs.name, "RandomSearch")


class TestDCMOA(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def test_run_returns_solutions(self):
        dcmoa = DCMOA(self.env, self.eval, rng=np.random.default_rng(42),
                      pop_size=10, max_generations=3)
        sols, history = dcmoa.run(verbose=False)
        self.assertIsInstance(sols, list)
        self.assertGreater(len(sols), 0)

    def test_archive_populated(self):
        dcmoa = DCMOA(self.env, self.eval, rng=np.random.default_rng(42),
                      pop_size=10, max_generations=3)
        dcmoa.run(verbose=False)
        self.assertGreater(len(dcmoa.archive), 0)

    def test_name(self):
        dcmoa = DCMOA(self.env, self.eval, rng=np.random.default_rng(42))
        self.assertEqual(dcmoa.name, "DCMOA")


class TestMADDPG(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def test_init_creates_actors(self):
        maddpg = MADDPG(self.env, self.eval, rng=np.random.default_rng(42))
        self.assertEqual(len(maddpg.actors), self.env.config.num_vehicles)

    def test_run_small_returns(self):
        maddpg = MADDPG(self.env, self.eval, rng=np.random.default_rng(42),
                        episodes=2, max_steps=3)
        sols, history = maddpg.run(verbose=False)
        self.assertIsInstance(sols, list)


class TestMATD3(unittest.TestCase):
    def setUp(self):
        self.env = DummyEnv()
        self.eval = ObjectiveEvaluator(self.env)

    def test_init_creates_actors(self):
        matd3 = MATD3(self.env, self.eval, rng=np.random.default_rng(42))
        self.assertEqual(len(matd3.actors), self.env.config.num_vehicles)

    def test_run_small_returns(self):
        matd3 = MATD3(self.env, self.eval, rng=np.random.default_rng(42),
                      episodes=2, max_steps=3)
        sols, history = matd3.run(verbose=False)
        self.assertIsInstance(sols, list)


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
