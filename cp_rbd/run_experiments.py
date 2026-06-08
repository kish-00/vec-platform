#!/usr/bin/env python3
"""CP-RBD: Critical-Path and Risk-Bounded Decomposition Simulation Framework.

Usage:
    python cp_rbd/run_experiments.py          # Full sweep (all seeds, ~30 min)
    python cp_rbd/run_experiments.py --quick  # Quick demo (3 seeds, 3 values, ~5 min)
    python cp_rbd/run_experiments.py --single # Single config demo (~1 min)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
from cp_rbd.config import RBDSimulationConfig
from cp_rbd.simulation import run_single_config, run_full_sweep
from cp_rbd.results import generate_all_figures
from cp_rbd.models import VECNetwork
from cp_rbd.objectives import ObjectiveCalculator


def main():
    quick = '--quick' in sys.argv
    single = '--single' in sys.argv

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'cp_rbd_results')
    os.makedirs(output_dir, exist_ok=True)

    config = RBDSimulationConfig()

    if single:
        print('=' * 60)
        print('CP-RBD: SINGLE CONFIG DEMO')
        print('=' * 60)
        seed = 42
        rng = np.random.default_rng(seed)
        network = VECNetwork(config, rng)
        obj_calc = ObjectiveCalculator(network)

        print(f'\nNetwork: V={config.num_vehicles}, R={config.num_mec_servers}')
        print(f'Total subtasks: {network.total_subtasks}')
        print(f'Applications: {sum(len(apps) for apps in network.applications.values())}\n')

        csv_path = run_single_config(config, seed, output_dir)
        print(f'\nResults saved to {csv_path}')

        print(f'\nGenerating figures from single-run results...')
        figures_dir = os.path.join(output_dir, 'figures')
        generate_all_figures(output_dir, figures_dir)
        print(f'Figures saved to {figures_dir}/')
        return

    print('=' * 60)
    print('CP-RBD: FULL PARAMETER SWEEP')
    print('=' * 60)
    print(f'Mode: {"QUICK" if quick else "FULL"}')
    print()

    t_start = time.time()
    all_csvs = run_full_sweep(config, output_dir, quick=quick)
    elapsed = time.time() - t_start

    print(f'\n{"=" * 60}')
    print(f'Simulation complete: {elapsed:.1f}s')
    print(f'{len(all_csvs)} sweep CSV files in {output_dir}/')

    print(f'\n{"=" * 60}')
    print('Generating publication-quality figures...')
    print(f'{"=" * 60}')
    figures_dir = os.path.join(output_dir, 'figures')
    generate_all_figures(output_dir, figures_dir)

    print(f'\n{"=" * 60}')
    print('ALL DONE.')
    print(f'  Data:     {output_dir}/')
    print(f'  Figures:  {figures_dir}/')
    print(f'  Run with --quick for faster demo, --single for single config test.')


if __name__ == '__main__':
    main()
