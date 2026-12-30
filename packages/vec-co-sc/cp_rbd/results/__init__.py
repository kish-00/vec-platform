import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
import glob
from typing import Optional

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'lines.linewidth': 1.8,
    'lines.markersize': 7,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
})


# Colorblind-friendly palette
CB_COLORS = {
    'CP-RBD': '#0072B2',
    'Local-Only': '#D55E00',
    'Full-Edge': '#009E73',
    'Random': '#F0E442',
    'Greedy-RSU': '#CC79A7',
    'TD3': '#56B4E9',
}
MARKERS = {
    'CP-RBD': 'o', 'Local-Only': 's', 'Full-Edge': 'D',
    'Random': 'v', 'Greedy-RSU': '^', 'TD3': 'P',
}


def _load_sweep_csv(data_dir: str, sweep_name: str) -> pd.DataFrame:
    path = os.path.join(data_dir, f'sweep_{sweep_name}.csv')
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def _aggregate(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate across seeds: mean + std."""
    return df.groupby(['algorithm', group_col]).agg(
        mean=('obj_energy', 'mean'),
        std=('obj_energy', 'std'),
        delay_mean=('obj_delay', 'mean'),
        delay_std=('obj_delay', 'std'),
        lb_mean=('obj_load_balance', 'mean'),
        lb_std=('obj_load_balance', 'std'),
        rel_mean=('obj_reliability', 'mean'),
        rel_std=('obj_reliability', 'std'),
        feas_mean=('feasible', 'mean'),
        time_mean=('time_seconds', 'mean'),
    ).reset_index()


def _line_plot(ax, df, x_col, y_mean, y_std, ylabel, title, legend=False):
    for algo in sorted(df['algorithm'].unique()):
        sub = df[df['algorithm'] == algo].sort_values(x_col)
        if len(sub) < 2:
            continue
        color = CB_COLORS.get(algo, '#333333')
        marker = MARKERS.get(algo, 'o')
        ax.errorbar(sub[x_col], sub[y_mean], yerr=sub[y_std],
                     color=color, marker=marker, label=algo,
                     capsize=3, capthick=1, markersize=6, linewidth=1.5)
    ax.set_xlabel(_label_for(x_col))
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if legend:
        ax.legend(framealpha=0.8, edgecolor='gray', fancybox=False)


def _label_for(param: str) -> str:
    labels = {
        'num_vehicles': 'Number of Vehicles',
        'num_mec_servers': 'Number of MEC Servers (RSUs)',
        'subtasks_per_app': 'DAG Size (Sub-tasks per Application)',
        'subtask_data_range': 'Task Data Size (MB)',
    }
    return labels.get(param, param)


def _sweep_param_values(param: str, df: pd.DataFrame):
    col = [c for c in ['num_vehicles', 'num_mec_servers', 'subtasks_per_app',
                        'subtask_data_range'] if c in df.columns]
    return sorted(df[col[0]].unique()) if col else []


def figure_energy_vs_vehicles(data_dir: str, save_dir: str):
    df = _load_sweep_csv(data_dir, 'num_vehicles')
    if df is None:
        return
    agg = _aggregate(df, 'num_vehicles')
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    _line_plot(ax, agg, 'num_vehicles', 'mean', 'std',
               'Total Energy Consumption (J)', '(a) Energy vs. Number of Vehicles',
               legend=True)
    fig.savefig(os.path.join(save_dir, 'fig_energy_vs_vehicles.pdf'))
    fig.savefig(os.path.join(save_dir, 'fig_energy_vs_vehicles.png'))
    plt.close(fig)


def figure_delay_vs_vehicles(data_dir: str, save_dir: str):
    df = _load_sweep_csv(data_dir, 'num_vehicles')
    if df is None:
        return
    agg = _aggregate(df, 'num_vehicles')
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    _line_plot(ax, agg, 'num_vehicles', 'delay_mean', 'delay_std',
               'DAG Completion Delay (s)', '(b) Delay vs. Number of Vehicles',
               legend=True)
    fig.savefig(os.path.join(save_dir, 'fig_delay_vs_vehicles.pdf'))
    fig.savefig(os.path.join(save_dir, 'fig_delay_vs_vehicles.png'))
    plt.close(fig)


def figure_balance_vs_vehicles(data_dir: str, save_dir: str):
    df = _load_sweep_csv(data_dir, 'num_vehicles')
    if df is None:
        return
    agg = _aggregate(df, 'num_vehicles')
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    _line_plot(ax, agg, 'num_vehicles', 'lb_mean', 'lb_std',
               'Load Imbalance (variance)', '(c) Load Balance vs. Number of Vehicles',
               legend=True)
    fig.savefig(os.path.join(save_dir, 'fig_balance_vs_vehicles.pdf'))
    fig.savefig(os.path.join(save_dir, 'fig_balance_vs_vehicles.png'))
    plt.close(fig)


def figure_reliability_vs_vehicles(data_dir: str, save_dir: str):
    df = _load_sweep_csv(data_dir, 'num_vehicles')
    if df is None:
        return
    agg = _aggregate(df, 'num_vehicles')
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    _line_plot(ax, agg, 'num_vehicles', 'rel_mean', 'rel_std',
               'Reliability Risk Score', '(d) Reliability Risk vs. Number of Vehicles',
               legend=True)
    fig.savefig(os.path.join(save_dir, 'fig_reliability_vs_vehicles.pdf'))
    fig.savefig(os.path.join(save_dir, 'fig_reliability_vs_vehicles.png'))
    plt.close(fig)


def figure_impact_rsu_count(data_dir: str, save_dir: str):
    df = _load_sweep_csv(data_dir, 'num_mec_servers')
    if df is None:
        return
    agg = _aggregate(df, 'num_mec_servers')

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i, (y_m, y_s, ylab) in enumerate([
        ('mean', 'std', 'Energy (J)'),
        ('delay_mean', 'delay_std', 'Delay (s)'),
        ('lb_mean', 'lb_std', 'Load Imbalance'),
        ('rel_mean', 'rel_std', 'Reliability Risk'),
    ]):
        _line_plot(axes[i], agg, 'num_mec_servers', y_m, y_s, ylab,
                   f'({chr(97+i)}) Impact of RSU Count', legend=(i == 3))
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig_impact_rsu_count.pdf'))
    fig.savefig(os.path.join(save_dir, 'fig_impact_rsu_count.png'))
    plt.close(fig)


def figure_impact_dag_size(data_dir: str, save_dir: str):
    df = _load_sweep_csv(data_dir, 'subtasks_per_app')
    if df is None:
        return
    agg = _aggregate(df, 'subtasks_per_app')

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i, (y_m, y_s, ylab) in enumerate([
        ('mean', 'std', 'Energy (J)'),
        ('delay_mean', 'delay_std', 'Delay (s)'),
        ('lb_mean', 'lb_std', 'Load Imbalance'),
        ('rel_mean', 'rel_std', 'Reliability Risk'),
    ]):
        _line_plot(axes[i], agg, 'subtasks_per_app', y_m, y_s, ylab,
                   f'({chr(97+i)}) Impact of DAG Size', legend=(i == 3))
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig_impact_dag_size.pdf'))
    fig.savefig(os.path.join(save_dir, 'fig_impact_dag_size.png'))
    plt.close(fig)


def figure_impact_data_size(data_dir: str, save_dir: str):
    df = _load_sweep_csv(data_dir, 'subtask_data_range')
    if df is None:
        return
    agg = _aggregate(df, 'subtask_data_range')

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for i, (y_m, y_s, ylab) in enumerate([
        ('mean', 'std', 'Energy (J)'),
        ('delay_mean', 'delay_std', 'Delay (s)'),
        ('lb_mean', 'lb_std', 'Load Imbalance'),
        ('rel_mean', 'rel_std', 'Reliability Risk'),
    ]):
        _line_plot(axes[i], agg, 'subtask_data_range', y_m, y_s, ylab,
                   f'({chr(97+i)}) Impact of Data Size', legend=(i == 3))
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig_impact_data_size.pdf'))
    fig.savefig(os.path.join(save_dir, 'fig_impact_data_size.png'))
    plt.close(fig)


def figure_convergence(data_dir: str, save_dir: str):
    """Plot real convergence data from recorded experiment output."""
    conv_files = sorted(glob.glob(os.path.join(data_dir, 'convergence_seed*.csv')))
    if not conv_files:
        import warnings
        warnings.warn('No convergence CSV files found; skipping convergence figure.')
        return

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors = {'cp_rbd': '#0072B2', 'td3': '#56E9B4'}

    for fpath in conv_files:
        df = pd.read_csv(fpath)
        for alg in df['algorithm'].unique():
            adf = df[df['algorithm'] == alg].sort_values('iteration')
            if alg == 'td3':
                ax.plot(adf['iteration'], adf['obj_energy'],
                        color=colors.get(alg, '#888888'), alpha=0.5, linewidth=0.8,
                        marker='.', markersize=2)
            else:
                ax.plot(adf['iteration'], adf['obj_energy'],
                        color=colors.get(alg, '#0072B2'), alpha=0.5, linewidth=0.8,
                        marker='.', markersize=2)
                ax.plot(adf['iteration'], adf['obj_delay'],
                        color='#D55E00', alpha=0.5, linewidth=0.8,
                        marker='.', markersize=2)

    # Overlay mean curves as thick lines
    for alg, color in [('cp_rbd', '#0072B2'), ('td3', '#56E9B4')]:
        all_dfs = [pd.read_csv(f) for f in conv_files]
        combined = pd.concat([d[d['algorithm'] == alg] for d in all_dfs], ignore_index=True)
        if combined.empty:
            continue
        mean = combined.groupby('iteration')[['obj_energy']].mean()
        if alg == 'cp_rbd':
            mean_d = combined.groupby('iteration')[['obj_delay']].mean()
            ax.plot(mean.index, mean['obj_energy'], color='#0072B2', linewidth=2.2,
                    label='CP-RBD Energy')
            ax.plot(mean_d.index, mean_d['obj_delay'], color='#D55E00', linewidth=2.2,
                    label='CP-RBD Delay')
        else:
            ax.plot(mean.index, mean['obj_energy'], color='#56E9B4', linewidth=2.2,
                    label='TD3 (reward)')

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Objective Value')
    ax.set_title('Convergence Behaviour')
    ax.legend()
    fig.savefig(os.path.join(save_dir, 'fig_convergence.pdf'))
    fig.savefig(os.path.join(save_dir, 'fig_convergence.png'))
    plt.close(fig)


def generate_table(data_dir: str, save_dir: str):
    """Generate a LaTeX-friendly comparison table from num_vehicles sweep."""
    df = _load_sweep_csv(data_dir, 'num_vehicles')
    if df is None:
        return

    summary = df.groupby('algorithm').agg({
        'obj_energy': ['mean', 'std'],
        'obj_delay': ['mean', 'std'],
        'obj_load_balance': ['mean', 'std'],
        'obj_reliability': ['mean', 'std'],
        'time_seconds': 'mean',
        'feasible': 'mean',
    }).round(4)

    path = os.path.join(save_dir, 'results_table.csv')
    summary.to_csv(path)
    print(f'Results table saved to {path}')

    try:
        latex = summary.to_latex()
        latex_path = os.path.join(save_dir, 'results_table.tex')
        with open(latex_path, 'w') as f:
            f.write(latex)
        print(f'LaTeX table saved to {latex_path}')
    except ImportError:
        # Manual fallback when jinja2 is too old for to_latex()
        lines = ['\\begin{table}[t]', '\\centering',
                 '\\caption{Mean $\\pm$ Std Performance Across All Configurations}',
                 '\\label{tab:results}', '\\begin{tabular}{lccccccc}', '\\toprule',
                 'Algorithm & Energy (J) & Delay (s) & Load Bal. & Rel. Risk & Time (s) & Feasible \\\\',
                 '\\midrule']
        for alg in summary.index:
            em = summary.loc[alg, ('obj_energy', 'mean')]
            es = summary.loc[alg, ('obj_energy', 'std')]
            dm = summary.loc[alg, ('obj_delay', 'mean')]
            ds = summary.loc[alg, ('obj_delay', 'std')]
            bm = summary.loc[alg, ('obj_load_balance', 'mean')]
            bs = summary.loc[alg, ('obj_load_balance', 'std')]
            rm = summary.loc[alg, ('obj_reliability', 'mean')]
            rs = summary.loc[alg, ('obj_reliability', 'std')]
            tm = summary.loc[alg, ('time_seconds', 'mean')]
            fm = summary.loc[alg, ('feasible', 'mean')]
            label = alg.replace('_', ' ').title().replace('Td3', 'TD3').replace('Cp Rbd', 'CP-RBD')
            lines.append(f'{label} & ${em}\\pm{es}$ & ${dm}\\pm{ds}$ & ${bm}\\pm{bs}$ & ${rm}\\pm{rs}$ & {tm}s & {fm:.0%} \\\\')
        lines.extend(['\\bottomrule', '\\end{tabular}', '\\end{table}'])
        latex_path = os.path.join(save_dir, 'results_table.tex')
        with open(latex_path, 'w') as f:
            f.write('\n'.join(lines))
        print(f'LaTeX table saved to {latex_path} (manual fallback)')


def figure_comparison_bar(data_dir: str, save_dir: str):
    df = _load_sweep_csv(data_dir, 'num_vehicles')
    if df is None:
        return

    agg = df.groupby('algorithm')[['obj_energy', 'obj_delay',
                                    'obj_load_balance', 'obj_reliability']].mean()

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(agg))
    w = 0.2
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
    for i, col in enumerate(['obj_energy', 'obj_delay', 'obj_load_balance', 'obj_reliability']):
        vals = agg[col].values
        vals = vals / (np.max(vals) + 1e-10)
        ax.bar(x + i * w, vals, w, label=col.replace('obj_', '').replace('_', ' ').title(),
               color=colors[i], alpha=0.85)

    ax.set_xticks(x + w * 1.5)
    ax.set_xticklabels(agg.index, rotation=30, ha='right')
    ax.set_ylabel('Normalized Objective Value (lower is better)')
    ax.set_title('Algorithm Comparison Summary')
    ax.legend()

    fig.savefig(os.path.join(save_dir, 'fig_comparison_bar.pdf'))
    fig.savefig(os.path.join(save_dir, 'fig_comparison_bar.png'))
    plt.close(fig)


def generate_all_figures(data_dir: str, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)

    print('Generating figures...')
    figure_energy_vs_vehicles(data_dir, save_dir)
    print('  fig_energy_vs_vehicles')

    figure_delay_vs_vehicles(data_dir, save_dir)
    print('  fig_delay_vs_vehicles')

    figure_balance_vs_vehicles(data_dir, save_dir)
    print('  fig_balance_vs_vehicles')

    figure_reliability_vs_vehicles(data_dir, save_dir)
    print('  fig_reliability_vs_vehicles')

    figure_impact_rsu_count(data_dir, save_dir)
    print('  fig_impact_rsu_count')

    figure_impact_dag_size(data_dir, save_dir)
    print('  fig_impact_dag_size')

    figure_impact_data_size(data_dir, save_dir)
    print('  fig_impact_data_size')

    figure_convergence(data_dir, save_dir)
    print('  fig_convergence')

    figure_comparison_bar(data_dir, save_dir)
    print('  fig_comparison_bar')

    generate_table(data_dir, save_dir)
    print('  results_table.csv + .tex')

    print(f'\nAll figures saved to {save_dir}/')
