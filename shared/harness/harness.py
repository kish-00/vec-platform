"""Unified comparison harness scaffold.

Runs methods from all packages (``cp-rbd``: 7 algorithms, ``sacra-pf``: 13
baselines + 4 ablations, ``vfc-offloading-rl``: RL vs greedy/conventional)
on identical candidate sets, schedulers, contact windows, admission, and
replay paths — enabling apples-to-apples comparison.

Status
------
Adapters exist per package (``packages/cp-rbd/src/adapters.py``,
``packages/sacra-pf/src/adapters_sacra.py``); ``scripts/cross_package_smoke.py``
runs the first cross-package comparison through this harness. Package runners
register their algorithms under the common ``MethodAdapter`` interface.
"""
from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from shared.runner import Runner


@dataclass
class MethodAdapter:
    """Wraps a package method so the harness can call it uniformly."""

    name: str
    package: str
    run: Callable[[str, float, int, int], Dict[str, float]]
    # (scenario, density, rep, seed) -> metrics


@dataclass
class ComparisonReport:
    cells: List[dict] = field(default_factory=list)
    summary: Dict[str, Dict[str, float]] = field(default_factory=dict)
    by_density: Dict[float, Dict[str, Dict[str, float]]] = field(
        default_factory=dict
    )


class CompareHarness:
    """Single harness that runs all registered methods on identical cells."""

    def __init__(self, global_seed: int = 42,
                 results_dir: str | Path = "results/raw"):
        self.runner = Runner(global_seed=global_seed,
                             results_dir=results_dir)
        self._registry: Dict[str, MethodAdapter] = {}

    def register(self, adapter: MethodAdapter) -> None:
        self._registry[adapter.name] = adapter

    def run_all(self, densities: List[float], reps: int,
                scenario: str = "default",
                resume: bool = True) -> ComparisonReport:
        """Run every registered method on every (density, rep) cell.

        All methods share paired per-cell seeds. Returns per-method summary
        statistics and per-density breakdowns.
        """
        methods = list(self._registry.keys())
        if not methods:
            return ComparisonReport()

        def run_method(method: str, scenario: str, density: float,
                       rep: int, seed: int) -> Dict[str, float]:
            adapter = self._registry[method]
            return adapter.run(scenario, density, rep, seed)

        cells = self.runner.run_cells(methods, densities, reps, run_method,
                                      scenario=scenario, resume=resume)

        # Aggregate summary: mean/std of each metric per method (all densities)
        summary: Dict[str, Dict[str, List[float]]] = {}
        # Per-density aggregation
        by_density: Dict[float, Dict[str, Dict[str, List[float]]]] = {}
        for c in cells:
            m = summary.setdefault(c.method, {})
            dmap = by_density.setdefault(c.density, {})
            dm = dmap.setdefault(c.method, {})
            for k, v in c.metrics.items():
                m.setdefault(k, []).append(v)
                dm.setdefault(k, []).append(v)

        agg: Dict[str, Dict[str, float]] = {}
        for method, metric_lists in summary.items():
            agg[method] = {}
            for metric, values in metric_lists.items():
                arr = np.asarray(values, dtype=float)
                agg[method][metric] = float(arr.mean())
                agg[method][f"{metric}_std"] = float(arr.std(ddof=1)
                                                      if arr.size > 1 else 0.0)

        by_density_agg: Dict[float, Dict[str, Dict[str, float]]] = {}
        for density, method_map in by_density.items():
            by_density_agg[density] = {}
            for method, metric_lists in method_map.items():
                by_density_agg[density][method] = {}
                for metric, values in metric_lists.items():
                    arr = np.asarray(values, dtype=float)
                    by_density_agg[density][method][metric] = float(arr.mean())
                    by_density_agg[density][method][
                        f"{metric}_std"] = float(arr.std(ddof=1)
                                                 if arr.size > 1 else 0.0)

        return ComparisonReport(cells=[asdict(c) for c in cells],
                                summary=agg,
                                by_density=by_density_agg)

    def paired_differences(
        self, report: ComparisonReport, method_a: str, method_b: str,
        metric: str,
    ) -> Dict[str, object]:
        """Paired per-cell difference between two methods at identical cells.

        Cells are matched by (density, rep), which the harness runs with the
        same seed (paired streams), so the difference controls for shared
        arrival/contact randomness. Cells where either method is missing the
        metric (or holds NaN/None) are excluded.

        Returns the mean difference ``method_a - method_b``, its sample std,
        a 95% CI (paired t), the pair count, and paired t / Wilcoxon p-values.
        All values are JSON-safe (None when not computable).
        """
        from scipy import stats as _stats

        by_method: Dict[str, Dict[Tuple[float, int], dict]] = {}
        for c in report.cells:
            by_method.setdefault(c["method"], {})[(c["density"], c["rep"])] = c

        ca = by_method.get(method_a, {})
        cb = by_method.get(method_b, {})
        rows: List[Tuple[Tuple[float, int], float, float]] = []
        for key in sorted(set(ca) & set(cb)):
            ma = ca[key]["metrics"].get(metric)
            mb = cb[key]["metrics"].get(metric)
            if ma is None or mb is None:
                continue
            fa, fb = float(ma), float(mb)
            if not (math.isfinite(fa) and math.isfinite(fb)):
                continue
            rows.append((key, fa, fb))

        n = len(rows)
        empty = {
            "method_a": method_a, "method_b": method_b, "metric": metric,
            "n_pairs": 0, "mean_diff": None, "std_diff": None,
            "ci_lo": None, "ci_hi": None, "p_ttest": None,
            "p_wilcoxon": None,
            "pairs": [],
        }
        if n == 0:
            return empty

        diffs = [fa - fb for _, fa, fb in rows]
        mean = sum(diffs) / n
        std = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
        a_vals = [fa for _, fa, _ in rows]
        b_vals = [fb for _, _, fb in rows]
        if n > 1 and std > 0.0:
            se = std / math.sqrt(n)
            tcrit = float(_stats.t.ppf(0.975, n - 1))
            ci_lo = mean - tcrit * se
            ci_hi = mean + tcrit * se
            _tres = _stats.ttest_rel(a_vals, b_vals)
            p_ttest = float(_tres.pvalue)
            if not math.isfinite(p_ttest):
                p_ttest = None
        else:
            ci_lo = ci_hi = mean
            p_ttest = None
        if any(d != 0.0 for d in diffs):
            try:
                p_wilcoxon = float(_stats.wilcoxon(a_vals, b_vals).pvalue)
            except ValueError:
                p_wilcoxon = None
        else:
            p_wilcoxon = 1.0

        return {
            "method_a": method_a,
            "method_b": method_b,
            "metric": metric,
            "n_pairs": n,
            "mean_diff": float(mean),
            "std_diff": std,
            "ci_lo": float(ci_lo),
            "ci_hi": float(ci_hi),
            "p_ttest": p_ttest,
            "p_wilcoxon": p_wilcoxon,
            "pairs": [{"density": k[0], "rep": k[1]} for k, _, _ in rows],
        }

    def to_csv(self, report: ComparisonReport, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for method, metrics in report.summary.items():
            row = {"method": method}
            row.update(metrics)
            rows.append(row)
        if not rows:
            # Write an empty CSV with just the header
            with open(path, "w", newline="") as fh:
                fh.write("method\n")
            return
        # Union of all metric keys across methods as fieldnames
        fields = ["method"]
        seen = set(fields)
        for row in rows:
            for k in row:
                if k not in seen:
                    fields.append(k)
                    seen.add(k)
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def to_csv_per_density(self, report: ComparisonReport, path: str | Path) -> None:
        """Write per-density breakdown: one row per (method, density).

        Includes ``density`` column so density-dependent differences are
        visible instead of being pooled into a single mean.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for density, method_map in report.by_density.items():
            for method, metrics in method_map.items():
                row = {"method": method, "density": density}
                row.update(metrics)
                rows.append(row)
        if not rows:
            with open(path, "w", newline="") as fh:
                fh.write("method,density\n")
            return
        fields = ["method", "density"]
        seen = set(fields)
        for row in rows:
            for k in row:
                if k not in seen:
                    fields.append(k)
                    seen.add(k)
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


__all__ = ["MethodAdapter", "ComparisonReport", "CompareHarness"]
