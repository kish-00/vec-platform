"""Shared experiment runner with deterministic seeding and checkpoint/resume.

Design principles
-----------------
- **Deterministic**: cell seed derived from ``(GLOBAL_SEED, density, rep)``
  drives the episode sampler and contact geometry so all methods at a cell
  receive identical arrival streams (paired streams).
- **Checkpoint/resume**: results written incrementally to ``results/raw/``;
  interrupted runs resume without recomputing completed cells.
- **Package-agnostic**: methods are plugged in through a thin adapter
  interface; see ``shared/runner/adapter.py`` concept below.

Status
------
Reference scaffold. The canonical per-package runners live in
``packages/sacra-pf/src/sacra/experiments/``; this module is the platform
wrapper planned for the next milestone.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np


@dataclass
class CellResult:
    method: str
    scenario: str
    density: float
    rep: int
    seed: int
    metrics: Dict[str, float] = field(default_factory=dict)


class Runner:
    """Deterministic experiment runner with per-cell checkpoint/resume."""

    def __init__(self, global_seed: int = 42,
                 results_dir: str | Path = "results/raw"):
        self.global_seed = int(global_seed)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self._rng = np.random.default_rng(self.global_seed)

    # ------------------------------------------------------------------
    # Seeding
    # ------------------------------------------------------------------
    def cell_seed(self, density: float, rep: int) -> int:
        """Derive a per-cell seed so all methods at a cell share streams.

        Deterministic across processes (uses SeedSequence, not Python's
        per-process randomized string hash).
        """
        density_int = int(round(density * 1e6))
        ss = np.random.SeedSequence([self.global_seed, density_int, rep])
        return int(ss.generate_state(1)[0])

    # ------------------------------------------------------------------
    # Checkpoint / resume
    # ------------------------------------------------------------------
    def _cell_path(self, method: str, density: float, rep: int) -> Path:
        safe = f"{method}_d{density:.6f}_r{rep}"
        return self.results_dir / f"cell_{safe}.json"

    def has_cell(self, method: str, density: float, rep: int) -> bool:
        return self._cell_path(method, density, rep).exists()

    def read_cell(self, method: str, density: float, rep: int) -> CellResult:
        with open(self._cell_path(method, density, rep)) as fh:
            data = json.load(fh)
        return CellResult(**data)

    def write_cell(self, result: CellResult) -> None:
        path = self._cell_path(result.method, result.density, result.rep)
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w") as fh:
            json.dump(asdict(result), fh, indent=2)
        tmp.replace(path)

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------
    def run_cells(self, methods: List[str], densities: List[float],
                  reps: int,
                  run_method: Callable[[str, float, int, int], Dict[str, float]],
                  resume: bool = True) -> List[CellResult]:
        """Run every (method, density, rep) cell.

        ``run_method(method, density, rep, seed)`` returns a dict of metrics.
        Completed cells are skipped when ``resume`` is True.
        """
        results: List[CellResult] = []
        total = len(methods) * len(densities) * reps
        done = 0
        for method in methods:
            for density in densities:
                for rep in range(reps):
                    done += 1
                    if resume and self.has_cell(method, density, rep):
                        results.append(self.read_cell(method, density, rep))
                        continue
                    seed = self.cell_seed(density, rep)
                    metrics = run_method(method, density, rep, seed)
                    result = CellResult(
                        method=method, scenario="default", density=density,
                        rep=rep, seed=seed, metrics=metrics,
                    )
                    self.write_cell(result)
                    results.append(result)
                    if done % 10 == 0 or done == total:
                        print(f"  [{done}/{total}] {method} "
                              f"d={density} r={rep} -> {metrics}")
        return results

    def summary(self) -> List[Dict[str, object]]:
        """Aggregate all checkpointed cells."""
        rows: List[Dict[str, object]] = []
        for path in sorted(self.results_dir.glob("cell_*.json")):
            with open(path) as fh:
                rows.append(json.load(fh))
        return rows


__all__ = ["Runner", "CellResult"]
