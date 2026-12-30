import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
import torch

from vec_cos_sc.config import VECSystemConfig
from vec_cos_sc.env import VECEnvironment
from vec_cos_sc.evaluation import ObjectiveEvaluator
from vec_cos_sc.algorithms import DCMOA, RandomSearch, NEBS, MADDPG, MATD3
from vec_cos_sc.analysis import run_analysis

SEED = 42
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def setup_scenario():
    config = VECSystemConfig(
        num_vehicles=10,
        num_mec_servers=4,
        num_services=5,
        max_storage_per_server=2,
        seed=SEED,
        rsu_positions=[(200.0,200.0),(500.0,200.0),(800.0,200.0),(500.0,500.0)],
    )
    rng = np.random.default_rng(SEED)
    env = VECEnvironment(config, rng=rng)
    evaluator = ObjectiveEvaluator(env)
    return config, env, evaluator, rng


def run_algorithm(algo_name, algo_class, env, evaluator, rng, **kwargs):
    print("=" * 70)
    print(f"  Running {algo_name}...")
    print("=" * 70)
    algo = algo_class(env, evaluator, rng=rng, **kwargs)
    t0 = time.time()
    try:
        pareto, convergence = algo.run(verbose=True)
        elapsed = time.time() - t0
        print(f"  [{algo_name}] Done in {elapsed:.2f}s | Pareto size: {len(pareto)}")
        return {"pareto": pareto, "convergence": convergence, "time": elapsed}
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  [{algo_name}] FAILED after {elapsed:.2f}s: {e}")
        import traceback
        traceback.print_exc()
        return {"pareto": [], "convergence": [], "time": elapsed}


def main():
    config, env, evaluator, rng = setup_scenario()

    results = {}

    results["RandomSearch"] = run_algorithm(
        "RandomSearch", RandomSearch, env, evaluator, rng,
        pop_size=40, max_generations=30,
    )

    results["NEBS"] = run_algorithm(
        "NEBS", NEBS, env, evaluator, rng,
    )

    results["DCMOA"] = run_algorithm(
        "DCMOA", DCMOA, env, evaluator, rng,
        pop_size=40, num_subpops=4, max_generations=30,
    )

    results["MADDPG"] = run_algorithm(
        "MADDPG", MADDPG, env, evaluator, rng,
        episodes=50, max_steps=10, batch_size=64,
        actor_lr=1e-4, critic_lr=1e-3, gamma=0.95, tau=0.01,
        noise_sigma=0.3,
    )

    results["MATD3"] = run_algorithm(
        "MATD3", MATD3, env, evaluator, rng,
        episodes=50, max_steps=10, batch_size=64,
        actor_lr=1e-4, critic_lr=1e-3, gamma=0.95, tau=0.01,
        policy_delay=2, policy_noise=0.2, noise_clip=0.5,
        noise_sigma=0.3,
    )

    run_analysis(results, output_dir=OUTPUT_DIR, config=config)

    print("=" * 70)
    print("  ALL ALGORITHMS COMPLETE")
    print("=" * 70)
    for name, data in results.items():
        t = data.get("time", 0)
        p = len(data.get("pareto", []))
        print(f"  {name:<20}  time={t:8.2f}s  pareto_size={p}")
    print(f"\n  Outputs saved to: {OUTPUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
