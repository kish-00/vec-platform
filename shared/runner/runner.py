"""Shared experiment runner with deterministic seeding and checkpoint/resume.

Design principles
-----------------
- **Deterministic**: cell seed derived from ``(GLOBAL_SEED, density, rep)``
  drives the episode sampler and contact geometry so all methods at a cell
  receive identical arrival streams (paired streams).
- **Checkpoint/resume**: results written incrementally to ``results/raw/``;
  interrupted runs resume without recomputing completed cells. A cell key
  includes ``(method, scenario, density, rep)`` plus a config fingerprint
  so stale checkpoints are never silently reused after algorithm changes.
- **Package-agnostic**: methods are plugged in through a thin adapter
  interface; see ``shared/harness/harness.py`` ``MethodAdapter``.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np


def _slug(value: str) -> str:
    """Filesystem-safe slug: keep alnum/dash/underscore, replace everything else."""
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in value)


def _slug_with_hash(value: str) -> str:
    """Slug plus a short hash so distinct names can't collide after slugging.

    ``a/b`` and ``a b`` both slug to ``a_b``; the hash suffix disambiguates
    them so one method's checkpoint never overwrites another's. The slug is
    truncated before the hash so very long names stay within filesystem
    filename limits.
    """
    slug = _slug(value)[:48]
    return f"{slug}_{hashlib.sha256(value.encode()).hexdigest()[:8]}"


def _coerce_metrics(metrics: Dict[str, object]) -> Dict[str, object]:
    """Coerce numpy / decimal scalar values to plain Python float/int for JSON.

    Non-finite floats (NaN / Inf) become None so checkpoints are strict-JSON
    safe (json.dump with allow_nan=False would otherwise raise). Cells read
    back carry None for missing metrics; consumers such as the harness treat
    None as NaN.
    """
    out: Dict[str, object] = {}
    for k, v in metrics.items():
        if isinstance(v, bool):
            out[k] = v
        elif isinstance(v, (np.floating, np.integer)):
            v = v.item()
            out[k] = v if (isinstance(v, int) or math.isfinite(v)) else None
        elif isinstance(v, float):
            out[k] = v if math.isfinite(v) else None
        elif isinstance(v, int):
            out[k] = v  # keep Python int as int
        else:
            try:
                f = float(v)
            except (TypeError, ValueError):
                out[k] = v
            else:
                out[k] = f if math.isfinite(f) else None
    return out


@dataclass
class CellResult:
    method: str
    scenario: str
    density: float
    rep: int
    seed: int
    metrics: Dict[str, float] = field(default_factory=dict)
    fingerprint: str = ""


def _code_fingerprint(root: Path) -> str:
    """Hash research code (shared/ + packages/*/src) so adapter/algorithm
    changes invalidate stale checkpoints even when config is unchanged."""
    cache_key = str(root)
    if cache_key in _CODE_FP_CACHE:
        return _CODE_FP_CACHE[cache_key]
    h = hashlib.sha256()
    files: List[Path] = []
    if (root / "shared").is_dir():
        files.extend(sorted((root / "shared").rglob("*.py")))
    pkgs: List[Path] = []
    if (root / "packages").is_dir():
        pkgs = sorted((root / "packages").glob("*/src"))
    for pkg in pkgs:
        if pkg.is_dir():
            files.extend(sorted(pkg.rglob("*.py")))
    if (root / "scripts").is_dir():
        files.extend(sorted((root / "scripts").rglob("*.py")))
    for f in files:
        if "__pycache__" in f.parts:
            continue
        try:
            data = f.read_bytes()
        except OSError:
            continue
        h.update(str(f.relative_to(root)).encode())
        h.update(data)
    fp = h.hexdigest()[:16]
    _CODE_FP_CACHE[cache_key] = fp
    return fp


_CODE_FP_CACHE: Dict[str, str] = {}


class Runner:
    """Deterministic experiment runner with per-cell checkpoint/resume."""

    def __init__(self, global_seed: int = 42,
                 results_dir: str | Path = "results/raw",
                 config: Optional[Dict[str, object]] = None):
        self.global_seed = int(global_seed)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.config = dict(config or {})
        # Fingerprint binds checkpoints to (seed, scenario, config, code) so a
        # change in any of these invalidates prior checkpoints instead of
        # reusing them; adapter/algorithm edits under shared/ or packages/*/src
        # invalidate stale cells automatically.
        self.fingerprint = self._compute_fingerprint()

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
    # Fingerprinting
    # ------------------------------------------------------------------
    def _compute_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(str(self.global_seed).encode())
        h.update(json.dumps(self.config, sort_keys=True, default=str).encode())
        root = Path(__file__).resolve().parents[2]
        h.update(_code_fingerprint(root).encode())
        return h.hexdigest()[:16]

    def cell_fingerprint(self, scenario: str) -> str:
        h = hashlib.sha256()
        h.update(self.fingerprint.encode())
        h.update(scenario.encode())
        return h.hexdigest()[:16]

    # ------------------------------------------------------------------
    # Checkpoint / resume
    # ------------------------------------------------------------------
    def _cell_path(self, method: str, scenario: str, density: float,
                   rep: int) -> Path:
        safe = (f"{_slug_with_hash(method)}_"
                f"{_slug_with_hash(scenario)}_"
                f"fp{self.cell_fingerprint(scenario)}_"
                f"d{density:.6f}_r{rep}")
        return self.results_dir / f"cell_{safe}.json"

    def has_cell(self, method: str, scenario: str, density: float,
                 rep: int) -> bool:
        return self._cell_path(method, scenario, density, rep).exists()

    def read_cell(self, method: str, scenario: str, density: float,
                  rep: int) -> CellResult:
        with open(self._cell_path(method, scenario, density, rep)) as fh:
            data = json.load(fh)
        return CellResult(**data)

    def write_cell(self, result: CellResult) -> None:
        path = self._cell_path(result.method, result.scenario,
                               result.density, result.rep)
        tmp = path.with_suffix(".json.tmp")
        payload = asdict(result)
        payload["metrics"] = _coerce_metrics(result.metrics)
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=2)
        tmp.replace(path)

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------
    def run_cells(self, methods: List[str], densities: List[float],
                  reps: int,
                  run_method: Callable[[str, str, float, int, int],
                                       Dict[str, float]],
                  scenario: str = "default",
                  resume: bool = True) -> List[CellResult]:
        """Run every (method, density, rep) cell.

        ``run_method(method, scenario, density, rep, seed)`` returns a dict of
        metrics. Completed cells are skipped when ``resume`` is True.
        """
        results: List[CellResult] = []
        total = len(methods) * len(densities) * reps
        done = 0
        cfg_fp = self.cell_fingerprint(scenario)
        for method in methods:
            for density in densities:
                for rep in range(reps):
                    done += 1
                    if resume and self.has_cell(method, scenario, density, rep):
                        results.append(
                            self.read_cell(method, scenario, density, rep)
                        )
                        continue
                    seed = self.cell_seed(density, rep)
                    metrics = run_method(method, scenario, density, rep, seed)
                    result = CellResult(
                        method=method, scenario=scenario, density=density,
                        rep=rep, seed=seed, metrics=metrics,
                        fingerprint=cfg_fp,
                    )
                    self.write_cell(result)
                    results.append(result)
                    if done % 10 == 0 or done == total:
                        print(f"  [{done}/{total}] {method} "
                              f"[{scenario}] d={density} r={rep} -> {metrics}")
        return results

    def summary(self) -> List[Dict[str, object]]:
        """Aggregate all checkpointed cells."""
        rows: List[Dict[str, object]] = []
        for path in sorted(self.results_dir.glob("cell_*.json")):
            with open(path) as fh:
                rows.append(json.load(fh))
        return rows


__all__ = ["Runner", "CellResult", "_slug", "_coerce_metrics"]
