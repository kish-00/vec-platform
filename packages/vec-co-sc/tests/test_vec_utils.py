"""Unit tests for VEC CO-SC utility/helper modules."""
import unittest
import numpy as np
import torch
import torch.nn as nn
from vec_cos_sc.config import VECSystemConfig
from vec_cos_sc.utils.replay import ReplayBuffer
from vec_cos_sc.utils.noise import GaussianNoise
from vec_cos_sc.algorithms.base import RunningNormalizer, _layer_init, Actor


class TestVECSystemConfig(unittest.TestCase):
    def setUp(self):
        self.cfg = VECSystemConfig()

    def test_default_values(self):
        self.assertEqual(self.cfg.num_vehicles, 20)
        self.assertEqual(self.cfg.num_mec_servers, 6)
        self.assertEqual(self.cfg.num_services, 8)
        self.assertEqual(len(self.cfg.rsu_positions), 6)

    def test_post_init_raises_on_mismatch(self):
        with self.assertRaises(AssertionError):
            VECSystemConfig(num_mec_servers=3,
                            rsu_positions=[(0, 0), (1, 1)])

    def test_as_array_keys(self):
        arr = self.cfg.as_array()
        expected_keys = {"F_local_GHz", "F_edge_GHz", "F_cloud_GHz",
                         "B_vehicle_edge_MHz", "B_edge_cloud_GHz",
                         "P_max_W", "T_max_ms"}
        self.assertEqual(set(arr.keys()), expected_keys)

    def test_as_array_conversions(self):
        arr = self.cfg.as_array()
        self.assertAlmostEqual(arr["F_local_GHz"], 2.0)
        self.assertAlmostEqual(arr["F_edge_GHz"], 20.0)
        self.assertAlmostEqual(arr["F_cloud_GHz"], 200.0)


class TestGaussianNoise(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.noise = GaussianNoise(dim=4, sigma=0.3, rng=self.rng)

    def test_sample_shape(self):
        n = self.noise.sample()
        self.assertEqual(n.shape, (4,))

    def test_sigma_decays(self):
        s0 = self.noise.sigma
        self.noise.sample()
        self.assertLess(self.noise.sigma, s0)

    def test_sigma_min_clamp(self):
        noise = GaussianNoise(dim=2, sigma=0.01, sigma_min=0.05, rng=self.rng)
        noise.sample()
        self.assertAlmostEqual(noise.sigma, 0.05)

    def test_reset_clamps_to_sigma_min(self):
        noise = GaussianNoise(dim=2, sigma=0.01, sigma_min=0.05, rng=self.rng)
        noise.sample()
        noise.reset()
        self.assertAlmostEqual(noise.sigma, 0.05)

    def test_reproducible_seed(self):
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        n1 = GaussianNoise(dim=3, rng=rng1)
        n2 = GaussianNoise(dim=3, rng=rng2)
        np.testing.assert_array_equal(n1.sample(), n2.sample())

    def test_sample_dtype(self):
        n = self.noise.sample()
        self.assertEqual(n.dtype, np.float32)


class TestReplayBuffer(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.buf = ReplayBuffer(capacity=10, num_agents=2,
                                obs_dim=3, action_dim=2, rng=self.rng)

    def test_initial_size(self):
        self.assertEqual(len(self.buf), 0)

    def test_add_and_len(self):
        obs = np.ones((2, 3), dtype=np.float32)
        act = np.ones((2, 2), dtype=np.float32)
        self.buf.add(obs, act, [1.0, 2.0], obs, False)
        self.assertEqual(len(self.buf), 1)

    def test_sample_shape(self):
        obs = np.ones((2, 3), dtype=np.float32)
        act = np.ones((2, 2), dtype=np.float32)
        for _ in range(5):
            self.buf.add(obs, act, [1.0, 2.0], obs, False)
        batch = self.buf.sample(3)
        self.assertEqual(len(batch), 5)
        self.assertEqual(batch[0].shape, (3, 2, 3))   # obs
        self.assertEqual(batch[1].shape, (3, 2, 2))   # actions
        self.assertEqual(batch[2].shape, (3, 2))      # rewards
        self.assertEqual(batch[3].shape, (3, 2, 3))   # next_obs
        self.assertEqual(batch[4].shape, (3, 2))      # dones

    def test_wrap_around(self):
        obs = np.zeros((2, 3), dtype=np.float32)
        act = np.zeros((2, 2), dtype=np.float32)
        for i in range(15):
            obs[:] = float(i)
            self.buf.add(obs, act, [1.0, 2.0], obs, False)
        self.assertEqual(len(self.buf), 10)  # capped at capacity

    def test_reproducible_sample(self):
        obs = np.ones((2, 3), dtype=np.float32)
        act = np.ones((2, 2), dtype=np.float32)
        for _ in range(10):
            self.buf.add(obs, act, [1.0, 2.0], obs, False)
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        buf1 = ReplayBuffer(10, 2, 3, 2, rng=rng1)
        buf2 = ReplayBuffer(10, 2, 3, 2, rng=rng2)
        for _ in range(10):
            buf1.add(obs, act, [1.0, 2.0], obs, False)
            buf2.add(obs, act, [1.0, 2.0], obs, False)
        s1 = buf1.sample(4)
        s2 = buf2.sample(4)
        np.testing.assert_array_equal(s1[0], s2[0])


class TestRunningNormalizer(unittest.TestCase):
    def setUp(self):
        self.rn = RunningNormalizer()

    def test_initial_state(self):
        self.assertEqual(self.rn.count, 0.0)
        self.assertEqual(self.rn.mean, 0.0)
        self.assertEqual(self.rn.M2, 0.0)

    def test_single_update(self):
        self.rn.update(5.0)
        self.assertEqual(self.rn.count, 1.0)
        self.assertEqual(self.rn.mean, 5.0)

    def test_convergence_to_true_stats(self):
        data = [2.0, 4.0, 6.0, 8.0, 10.0]
        for x in data:
            self.rn.update(x)
        self.assertAlmostEqual(self.rn.mean, 6.0)
        self.assertAlmostEqual(self.rn.var(), 8.0)

    def test_normalize_early_no_scaling(self):
        # count < 2: returns centered but not scaled
        rn = RunningNormalizer()
        result = rn.normalize(5.0)
        self.assertAlmostEqual(result, 5.0)

    def test_normalize_after_update(self):
        data = [2.0, 4.0, 6.0, 8.0, 10.0]
        for x in data:
            self.rn.update(x)
        # After 5 updates, count=5, mean=6, var=8, std = sqrt(8)+1e-8 ≈ 2.828
        result = self.rn.normalize(6.0)
        self.assertAlmostEqual(result, 0.0, places=5)

    def test_normalize_standardization(self):
        data = [0.0, 10.0]
        for x in data:
            self.rn.update(x)
        # mean=5, var=25, std=5
        result = self.rn.normalize(5.0)
        self.assertAlmostEqual(result, 0.0, places=5)

    def test_epsilon_prevents_divzero(self):
        rn = RunningNormalizer(epsilon=1e-4)
        rn.update(100.0)
        # count=1, var=0, with count<2 guard returns centered
        result = rn.normalize(100.0)
        self.assertAlmostEqual(result, 0.0)


class TestLayerInit(unittest.TestCase):
    def test_orthogonal_init_scales_columns(self):
        layer = _layer_init(nn.Linear(10, 20))
        with torch.no_grad():
            w = layer.weight
            w_norm = w.norm(p=2, dim=0).mean().item()
        self.assertAlmostEqual(w_norm, np.sqrt(2.0), places=1)

    def test_biases_zeros(self):
        layer = _layer_init(nn.Linear(5, 3))
        self.assertTrue(torch.allclose(layer.bias, torch.zeros(3)))

    def test_custom_std(self):
        layer = _layer_init(nn.Linear(4, 4), std=0.01)
        with torch.no_grad():
            w_norm = layer.weight.norm(p=2, dim=1).mean().item()
        self.assertAlmostEqual(w_norm, 0.01, places=2)


class TestActor(unittest.TestCase):
    def setUp(self):
        self.actor = Actor(obs_dim=6, action_dim=4, hidden=32)

    def test_forward_shape(self):
        obs = torch.randn(2, 6)
        out = self.actor(obs)
        self.assertEqual(out.shape, (2, 4))

    def test_output_in_tanh_range(self):
        obs = torch.randn(10, 6)
        out = self.actor(obs)
        self.assertTrue(torch.all(out >= -1.0))
        self.assertTrue(torch.all(out <= 1.0))

    def test_different_batch_sizes(self):
        for bs in [1, 4, 16]:
            obs = torch.randn(bs, 6)
            out = self.actor(obs)
            self.assertEqual(out.shape, (bs, 4))


if __name__ == "__main__":
    unittest.main()
