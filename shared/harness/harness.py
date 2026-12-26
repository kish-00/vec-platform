"""Unified comparison harness scaffold.

Runs methods from all packages (``cp-rbd``: 7 algorithms, ``sacra-pf``: 13
baselines + 4 ablations, ``vfc-offloading-rl``: RL vs greedy/conventional)
on identical candidate sets, schedulers, contact windows, admission, and
replay paths — enabling apples-to-apples comparison.

Status
------
Scaffold. Package runners register their algorithms under a common
``MethodAdapter`` interface; unification is the next milestone after
consolidation.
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
    run: Callable[[float, int, int], Dict[str, float]]
    # density, rep, seed -> metrics


@dataclass
class ComparisonReport:
    cells: List[dict] = field(default_factory=list)
    summary: Dict[str, Dict[str, float]] = field(default_factory=dict)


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
                resume: bool = True) -> ComparisonReport:
        methods = list(self._registry.keys())

        def run_method(method: str, density: float, rep: int,
                       seed: int) -> Dict[str, float]:
            adapter = self._registry[method]
            return adapter.run(density, rep, seed)

        cells = self.runner.run_cells(methods, densities, reps, run_method,
                                      resume=resume)

        # Aggregate summary: mean of each metric per method
        summary: Dict[str, Dict[str, List[float]]] = {}
        for c in cells:
            m = summary.setdefault(c.method, {})
            for k, v in c.metrics.items():
                m.setdefault(k, []).append(v)

        agg: Dict[str, Dict[str, float]] = {}
        for method, metric_lists in summary.items():
            agg[method] = {}
            for metric, values in metric_lists.items():
                agg[method][metric] = float(np.mean(values))
                agg[method][f"{metric}_std"] = float(np.std(values))

        return ComparisonReport(cells=[asdict(c) for c in cells],
                                summary=agg)

    def to_csv(self, report: ComparisonReport, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for method, metrics in report.summary.items():
            row = {"method": method}
            row.update(metrics)
            rows.append(row)
        if rows:
            fields = ["method"] + sorted(k for k in rows[0] if k != "method")
            with open(path, "w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)


__all__ = ["MethodAdapter", "ComparisonReport", "CompareHarness"]
