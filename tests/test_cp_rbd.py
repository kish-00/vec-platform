"""Unit tests for CP-RBD modules."""
import unittest
import numpy as np
import torch
import tempfile, os
from cp_rbd.config import RBDSimulationConfig
from cp_rbd.models import VECNetwork, CPRBDSolution, DAGApplication
from cp_rbd.algorithms import CPRBD, TD3Baseline, LocalOnly, FullEdgeOffload, RandomOffload
from cp_rbd.objectives import ObjectiveCalculator


class TestRBDSimulationConfig(unittest.TestCase):
    def test_default_values(self):
        cfg = RBDSimulationConfig()
        self.assertEqual(cfg.num_vehicles, 10)
        self.assertEqual(cfg.num_mec_servers, 4)
        self.assertEqual(cfg.population_size, 100)

    def test_max_subtasks(self):
        cfg = RBDSimulationConfig(subtasks_per_app=(4, 12))
        self.assertEqual(cfg.max_subtasks, 12)

    def test_validate_passes(self):
        cfg = RBDSimulationConfig()
        cfg.validate()


class TestCPRBDSolution(unittest.TestCase):
    def setUp(self):
        self.cfg = RBDSimulationConfig(num_vehicles=5, num_mec_servers=3)
        self.rng = np.random.default_rng(42)
        self.net = VECNetwork(self.cfg, self.rng)

    def test_init_creates_arrays(self):
        sol = CPRBDSolution(self.cfg, self.net.total_subtasks)
        self.assertEqual(len(sol.offload_target), self.net.total_subtasks)
        self.assertEqual(sol.P_tx.shape, (5, 3))
        self.assertEqual(sol.B_alloc.shape, (5, 3))

    def test_random_initialize(self):
        sol = CPRBDSolution(self.cfg, self.net.total_subtasks)
        sol.random_initialize(self.net, self.rng)
        self.assertTrue(np.all(sol.offload_target >= -1))
        self.assertTrue(np.all(sol.cpu_freq > 0))

    def test_clone_independence(self):
        sol = CPRBDSolution(self.cfg, self.net.total_subtasks)
        sol.random_initialize(self.net, self.rng)
        clone = sol.clone()
        clone.offload_target[0] = 999
        self.assertNotEqual(sol.offload_target[0], clone.offload_target[0])


class TestVECNetwork(unittest.TestCase):
    def setUp(self):
        self.cfg = RBDSimulationConfig(
            num_vehicles=5, num_mec_servers=3,
            rsu_positions=[(0, 0), (100, 100), (200, 200)]
        )
        self.rng = np.random.default_rng(42)

    def test_vehicle_positions_shape(self):
        net = VECNetwork(self.cfg, self.rng)
        self.assertEqual(net.vehicle_positions.shape, (5, 2))

    def test_vehicle_speeds_shape(self):
        net = VECNetwork(self.cfg, self.rng)
        self.assertEqual(len(net.vehicle_speeds), 5)

    def test_rsu_positions(self):
        net = VECNetwork(self.cfg, self.rng)
        self.assertEqual(net.rsu_positions.shape, (3, 2))

    def test_total_subtasks_positive(self):
        net = VECNetwork(self.cfg, self.rng)
        self.assertGreater(net.total_subtasks, 0)

    def test_app_map_exists(self):
        net = VECNetwork(self.cfg, self.rng)
        self.assertGreater(len(net.app_map), 0)


class TestLocalOnly(unittest.TestCase):
    def setUp(self):
        self.cfg = RBDSimulationConfig(
            num_vehicles=3, num_mec_servers=2,
            rsu_positions=[(0, 0), (200, 200)]
        )
        self.rng = np.random.default_rng(42)
        self.net = VECNetwork(self.cfg, self.rng)
        self.obj = ObjectiveCalculator(self.net)

    def test_run_returns_solution(self):
        algo = LocalOnly(self.cfg, self.net, self.obj)
        sol = algo.run(self.rng)
        self.assertIsInstance(sol, CPRBDSolution)
        self.assertTrue(np.all(sol.offload_target == -1))


class TestFullEdgeOffload(unittest.TestCase):
    def setUp(self):
        self.cfg = RBDSimulationConfig(
            num_vehicles=3, num_mec_servers=2,
            rsu_positions=[(0, 0), (200, 200)]
        )
        self.rng = np.random.default_rng(42)
        self.net = VECNetwork(self.cfg, self.rng)
        self.obj = ObjectiveCalculator(self.net)

    def test_run_returns_solution(self):
        algo = FullEdgeOffload(self.cfg, self.net, self.obj)
        sol = algo.run(self.rng)
        self.assertIsInstance(sol, CPRBDSolution)


class TestTD3Baseline(unittest.TestCase):
    def setUp(self):
        self.cfg = RBDSimulationConfig(
            num_vehicles=3, num_mec_servers=2,
            rsu_positions=[(0, 0), (200, 200)]
        )
        self.rng = np.random.default_rng(42)
        self.net = VECNetwork(self.cfg, self.rng)
        self.obj = ObjectiveCalculator(self.net)
        self.td3 = TD3Baseline(self.cfg, self.net, self.obj)

    def test_init_creates_networks(self):
        self.assertIsNotNone(self.td3.actor)
        self.assertIsNotNone(self.td3.critic1)
        self.assertIsNotNone(self.td3.critic2)

    def test_run_returns_solution(self):
        cfg = RBDSimulationConfig(
            num_vehicles=2, num_mec_servers=2,
            rsu_positions=[(0, 0), (200, 200)],
            td3_episodes=3
        )
        rng = np.random.default_rng(42)
        net = VECNetwork(cfg, rng)
        obj = ObjectiveCalculator(net)
        td3 = TD3Baseline(cfg, net, obj)
        sol = td3.run(rng)
        self.assertIsInstance(sol, CPRBDSolution)

    def test_actor_output_range(self):
        state_dim = 2 + self.cfg.num_mec_servers + self.cfg.num_mec_servers
        s = torch.randn(10, state_dim)
        a = self.td3.actor(s)
        self.assertTrue(torch.all(a >= -1.0))
        self.assertTrue(torch.all(a <= 1.0))

    def test_private_act_returns_numpy(self):
        state_dim = 2 + self.cfg.num_mec_servers + self.cfg.num_mec_servers
        state = np.random.randn(state_dim).astype(np.float32)
        action = self.td3._act(state)
        self.assertIsInstance(action, np.ndarray)

    def test_private_train_step_updates(self):
        state_dim = 2 + self.cfg.num_mec_servers + self.cfg.num_mec_servers
        act_dim = self.td3.a_dim
        state = np.random.randn(state_dim).astype(np.float32)
        for _ in range(self.cfg.td3_batch_size + 1):
            action = self.td3._act(state)
            next_state = state + 0.01 * np.random.randn(state_dim).astype(np.float32)
            reward = float(np.random.randn())
            self.td3.replay.add(state, action, reward, next_state)
            state = next_state
        prev = self.td3.critic1.fc1.weight.clone()
        self.td3._train_step()
        self.assertFalse(torch.allclose(prev, self.td3.critic1.fc1.weight),
                         msg="Critic weights should change after train step")


class TestCPRBD(unittest.TestCase):
    def setUp(self):
        self.cfg = RBDSimulationConfig(
            num_vehicles=3, num_mec_servers=2,
            rsu_positions=[(0, 0), (200, 200)],
            population_size=10, max_iterations=5
        )
        self.rng = np.random.default_rng(42)
        self.net = VECNetwork(self.cfg, self.rng)
        self.obj = ObjectiveCalculator(self.net)
        self.cp_rbd = CPRBD(self.cfg, self.net, self.obj)

    def test_run_returns_solution(self):
        result = self.cp_rbd.run(self.rng)
        self.assertIsInstance(result, CPRBDSolution)

    def test_convergence_history(self):
        self.cp_rbd.run(self.rng)
        self.assertGreater(len(self.cp_rbd.convergence_history), 0)

    def test_archive_populated(self):
        self.cp_rbd.run(self.rng)
        self.assertGreater(len(self.cp_rbd.archive), 0)

    def test_reproducible_seed(self):
        rng1 = np.random.default_rng(777)
        rng2 = np.random.default_rng(777)
        net1 = VECNetwork(self.cfg, rng1)
        net2 = VECNetwork(self.cfg, rng2)
        obj1 = ObjectiveCalculator(net1)
        obj2 = ObjectiveCalculator(net2)
        c1 = CPRBD(self.cfg, net1, obj1)
        c2 = CPRBD(self.cfg, net2, obj2)
        result1 = c1.run(rng1)
        result2 = c2.run(rng2)
        self.assertIsInstance(result1, CPRBDSolution)
        self.assertIsInstance(result2, CPRBDSolution)
        np.testing.assert_array_equal(result1.offload_target,
                                      result2.offload_target)


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
