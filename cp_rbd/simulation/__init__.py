import numpy as np
import time
import csv
import os
from typing import Dict, List, Tuple
from ..config import RBDSimulationConfig
from ..models import VECNetwork, CPRBDSolution
from ..objectives import ObjectiveCalculator
from ..algorithms import (CPRBD, LocalOnly, FullEdgeOffload,
                          RandomOffload, GreedyNearestRSU, TD3Baseline)


ALGO_NAMES = {
    'cp_rbd': 'CP-RBD',
    'local_only': 'Local-Only',
    'full_edge': 'Full-Edge',
    'random': 'Random',
    'greedy_rsu': 'Greedy-RSU',
    'td3': 'TD3',
}


def get_algorithms(config, network, obj):
    return {
        'cp_rbd': CPRBD(config, network, obj),
        'local_only': LocalOnly(config, network, obj),
        'full_edge': FullEdgeOffload(config, network, obj),
        'random': RandomOffload(config, network, obj),
        'greedy_rsu': GreedyNearestRSU(config, network, obj),
        'td3': TD3Baseline(config, network, obj),
    }


def run_single_experiment(config: RBDSimulationConfig, seed: int,
                          save_dir: str = None) -> Dict:
    rng = np.random.default_rng(seed)
    network = VECNetwork(config, rng)
    obj = ObjectiveCalculator(network)
    algos = get_algorithms(config, network, obj)

    results = {}
    convergence_data = {}
    for key, algo in algos.items():
        start = time.time()
        sol = algo.run(rng)
        elapsed = time.time() - start
        results[key] = {
            'objectives': sol.objectives.tolist(),
            'constraint_violations': float(sol.constraint_violations),
            'feasible': bool(sol.feasible),
            'time_seconds': round(elapsed, 2),
        }
        if hasattr(algo, 'convergence_history') and algo.convergence_history:
            convergence_data[key] = algo.convergence_history

    # Save convergence data
    if save_dir and convergence_data:
        os.makedirs(save_dir, exist_ok=True)
        conv_path = os.path.join(save_dir, f'convergence_seed{seed}.csv')
        with open(conv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['algorithm', 'iteration', 'obj_energy', 'obj_delay',
                             'obj_balance', 'obj_reliability'])
            for alg, hist in convergence_data.items():
                for entry in hist:
                    if alg == 'td3':
                        # TD3: (ep, reward, best_reward)
                        writer.writerow([alg, entry[0], entry[1], entry[2], '', ''])
                    else:
                        # CP-RBD: (gen, energy, delay, balance, reliability)
                        writer.writerow([alg, entry[0], entry[1], entry[2], entry[3], entry[4]])

    return results


def run_parameter_sweep(
    base_config: RBDSimulationConfig,
    param_name: str,
    param_values: List,
    seeds: List[int],
    output_dir: str
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f'sweep_{param_name}.csv')

    rows = []
    for pv in param_values:
        cfg = RBDSimulationConfig(**{k: v for k, v in base_config.__dict__.items()
                                      if not k.startswith('_')})
        setattr(cfg, param_name, pv)
        if param_name == 'num_mec_servers':
            cfg.rsu_positions = _generate_rsu_positions(pv)
        cfg.validate()

        print(f'\n=== Sweep {param_name}={pv} ===')
        for seed in seeds:
            print(f'  seed={seed} ...')
            try:
                results = run_single_experiment(cfg, seed, save_dir=output_dir)
                for algo, r in results.items():
                    rows.append({
                        param_name: pv,
                        'seed': seed,
                        'algorithm': algo,
                        'obj_energy': r['objectives'][0],
                        'obj_delay': r['objectives'][1],
                        'obj_load_balance': r['objectives'][2],
                        'obj_reliability': r['objectives'][3],
                        'constraint_violations': r['constraint_violations'],
                        'feasible': r['feasible'],
                        'time_seconds': r['time_seconds'],
                    })
            except Exception as e:
                print(f'    ERROR: {e}')
                for algo in ALGO_NAMES:
                    rows.append({
                        param_name: pv,
                        'seed': seed,
                        'algorithm': algo,
                        'obj_energy': -1,
                        'obj_delay': -1,
                        'obj_load_balance': -1,
                        'obj_reliability': -1,
                        'constraint_violations': -1,
                        'feasible': False,
                        'time_seconds': -1,
                    })

    with open(csv_path, 'w', newline='') as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print(f'\nSaved {len(rows)} results to {csv_path}')
    return csv_path


def _generate_rsu_positions(R: int) -> List[Tuple[float, float]]:
    positions = []
    area = 1000.0
    if R == 1:
        positions = [(500, 500)]
    elif R == 2:
        positions = [(300, 500), (700, 500)]
    elif R == 3:
        positions = [(250, 250), (500, 500), (750, 750)]
    elif R == 4:
        positions = [(200, 200), (500, 200), (800, 200), (500, 500)]
    elif R == 6:
        positions = [(200, 200), (400, 200), (600, 200),
                     (200, 500), (500, 500), (800, 200)]
    elif R == 8:
        positions = [(150, 150), (350, 150), (550, 150), (750, 150),
                     (250, 450), (500, 450), (750, 450), (500, 750)]
    else:
        for r in range(R):
            angle = 2 * np.pi * r / R
            x = 500 + 300 * np.cos(angle)
            y = 500 + 300 * np.sin(angle)
            positions.append((float(x), float(y)))
    return positions


def run_full_sweep(base_config: RBDSimulationConfig, output_dir: str, quick: bool = False):
    seeds = [42, 123, 256] if quick else base_config.random_seeds

    sweeps = [
        ('num_vehicles', [5, 10, 15, 20, 30]),
        ('num_mec_servers', [2, 3, 4, 6, 8]),
        ('subtasks_per_app', [(3, 5), (5, 8), (6, 12), (8, 16)]),
        ('subtask_data_range', [(0.5, 2.0), (1.0, 5.0), (2.0, 10.0), (5.0, 20.0)]),
    ]

    if quick:
        sweeps = [(n, v[:3]) for n, v in sweeps]

    all_csvs = []
    for param_name, param_values in sweeps:
        csv_path = run_parameter_sweep(base_config, param_name, param_values, seeds, output_dir)
        all_csvs.append(csv_path)

    return all_csvs


def run_single_config(config: RBDSimulationConfig, seed: int, output_dir: str) -> str:
    """Run all algorithms on a single config, return CSV with results."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f'results_seed{seed}.csv')

    rng = np.random.default_rng(seed)
    network = VECNetwork(config, rng)
    obj = ObjectiveCalculator(network)
    algos = get_algorithms(config, network, obj)

    rows = []
    convergence_data = {}
    for key, algo in algos.items():
        start = time.time()
        sol = algo.run(rng)
        elapsed = time.time() - start

        rows.append({
            'seed': seed,
            'algorithm': ALGO_NAMES.get(key, key),
            'obj_energy': float(sol.objectives[0]),
            'obj_delay': float(sol.objectives[1]),
            'obj_load_balance': float(sol.objectives[2]),
            'obj_reliability': float(sol.objectives[3]),
            'constraint_violations': float(sol.constraint_violations),
            'feasible': int(sol.feasible),
            'time_seconds': round(elapsed, 2),
        })
        if hasattr(algo, 'convergence_history') and algo.convergence_history:
            convergence_data[key] = algo.convergence_history

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Save convergence data from this single run
    conv_path = os.path.join(output_dir, f'convergence_seed{seed}.csv')
    with open(conv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['algorithm', 'iteration', 'obj_energy', 'obj_delay',
                         'obj_balance', 'obj_reliability'])
        for alg, hist in convergence_data.items():
            for entry in hist:
                if alg == 'td3':
                    writer.writerow([alg, entry[0], entry[1], entry[2], '', ''])
                else:
                    writer.writerow([alg, entry[0], entry[1], entry[2], entry[3], entry[4]])

    return csv_path
