"""SACRA-PF MethodAdapters for the shared comparison harness.

Wraps sacra.experiments.runner.run_cell so SACRA-PF (and its baselines /
ablations) run inside ``shared/harness`` cells. SACRA-PF keeps its own
paired-stream protocol (stream seed from (GLOBAL_SEED, density, rep) only),
so the harness cell seed is ignored by design -- every method at a
(density, rep) cell already receives identical arrival streams and contact
geometry; the method-name hash offsets only the method's own policy/learner
randomness. See packages/sacra-pf/src/sacra/experiments/runner.py.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

_REPO = Path(__file__).resolve().parents[3]
_SRC = _REPO / "packages" / "sacra-pf" / "src"
for _p in (str(_REPO), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared.harness import MethodAdapter  # noqa: E402

_W: Dict[str, object] = {}


def _sampler(ds_root: str):
    if ds_root not in _W:
        from sacra.data.schema import validate_dir
        from sacra.data.ingest import EpisodeSampler
        from sacra.config import SystemConfig
        _W[ds_root] = {
            "sampler": EpisodeSampler(validate_dir(ds_root), SystemConfig()),
            "cfg": SystemConfig(),
        }
    return _W[ds_root]


def make_sacra_adapter(method: str, ds_root: str | None = None) -> MethodAdapter:
    """Adapter for one SACRA-PF method (main, baseline, or ablation)."""
    root = ds_root or str(_REPO / "packages" / "sacra-pf" / "data" / "reference")

    def run(scenario: str, density: float, rep: int, seed: int) -> Dict[str, float]:
        from sacra.experiments.runner import run_cell
        pool = _sampler(root)
        m = run_cell(method, int(density), int(rep), pool["sampler"],
                     pool["cfg"])
        out: Dict[str, float] = {
            "R_adm": float(m["R_adm"]),
            "R_service": float(m["R_service"]) if m["R_service"] == m["R_service"] else float("nan"),
            "R_miss": float(m["R_miss"]) if m["R_miss"] == m["R_miss"] else float("nan"),
            "Coverage": float(m["coverage"]) if m["coverage"] == m["coverage"] else float("nan"),
            "J_D": float(m["mean_delay"]) if m["mean_delay"] == m["mean_delay"] else float("nan"),
            "J_E": float(m["mean_energy"]) if m["mean_energy"] == m["mean_energy"] else float("nan"),
            "arrivals": float(m["arrivals"]),
            "admitted": float(m["admitted"]),
            "replay_fail": float(m["replay_fail"]),
        }
        return out

    return MethodAdapter(name=method, package="sacra-pf", run=run)
