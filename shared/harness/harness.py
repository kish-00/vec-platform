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
