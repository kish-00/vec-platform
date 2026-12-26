"""CP-RBD MethodAdapters for the shared comparison harness.

Wraps packages/deadline-risk bridge cells so each CP-RBD algorithm runs inside
``shared/harness`` cells with paired per-cell seeds (the harness cell seed
drives scenario construction, so all methods at a cell share the arrival
streams / contact geometry; the algorithm name hash offsets only RL-agent
init). Policy variants (``+confDR`` certified conformal admission,
``+gauss`` Eq. (29) chance constraint) are registered as separate methods and
evaluated offline on identical records per cell.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

_REPO = Path(__file__).resolve().parents[3]
for _p in (str(_REPO), str(_REPO / "packages" / "deadline-risk" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared.harness import MethodAdapter  # noqa: E402

import bridge as dr_bridge  # noqa: E402
import sacra_bridge  # noqa: E402

ALGOS = ["Local", "FullEdge", "Random", "Greedy", "DQN", "TD3", "CP-RBD"]


def _flatten(pol: Dict[str, float], policy: str) -> Dict[str, float]:
    out: Dict[str, float] = {
        "R_adm": pol["R_adm"],
        "R_service": pol["R_service"],
        "R_miss": pol["R_miss"],
        "J_D": pol["j_d_mean"],
        "J_E": pol["j_e_mean"],
        "offered": pol["offered"],
    }
    if policy == "confDR":
        out["Coverage"] = pol.get("diag_coverage_admitted", float("nan"))
        out["n_admitted"] = pol.get("n_admitted", float("nan"))
        out["q_finite"] = pol.get("q_finite", float("nan"))
    elif policy == "gauss":
        out["cov_bound_gauss"] = pol.get("cov_bound_gauss", float("nan"))
        out["n_admitted"] = pol.get("n_admitted", float("nan"))
    else:
        out["n_admitted"] = pol["offered"]
    return out


def make_cprbd_adapter(algo: str, policy: str = "none") -> MethodAdapter:
    name = algo if policy == "none" else f"{algo}+{policy}"

    def run(scenario: str, density: float, rep: int, seed: int) -> Dict[str, float]:
        cell = dr_bridge.run_cprbd_cell(algo, int(density), int(rep), int(seed),
                                        n_slots=4)
        if policy == "sacraConf":
            sp = sacra_bridge.evaluate_sacra_policy(cell)
            out = {
                "R_adm": sp["R_adm"],
                "R_service": sp["R_service"],
                "R_miss": sp["R_miss"],
                "J_D": float("nan"),
                "J_E": float("nan"),
                "offered": sp["offered"],
                "Coverage": sp["cov_joint_admitted"],
                "n_admitted": sp["n_admitted"],
                "q_finite": sp["q_finite"],
            }
            return out
        pols = dr_bridge.evaluate_policies(cell)
        return _flatten(pols[policy], policy)

    return MethodAdapter(name=name, package="cp-rbd", run=run)


def register_all(harness) -> None:
    for algo in ALGOS:
        harness.register(make_cprbd_adapter(algo, "none"))
    harness.register(make_cprbd_adapter("CP-RBD", "confDR"))
    harness.register(make_cprbd_adapter("CP-RBD", "gauss"))
    harness.register(make_cprbd_adapter("CP-RBD", "sacraConf"))
    harness.register(make_cprbd_adapter("Greedy", "confDR"))
    harness.register(make_cprbd_adapter("Greedy", "sacraConf"))
    harness.register(make_cprbd_adapter("TD3", "confDR"))
