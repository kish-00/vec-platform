"""SACRA-PF joint conformal admission (Eq. 48-56) applied to CP-RBD cells.

Cross-package Option A layer: CP-RBD placements are scored through SACRA-PF's
own ``ConformalModel`` (joint delay+energy max-score, MAD scales, finite-sample
quantile, Eq. 56 admission with context support) instead of the delay-only
variant in ``shared/conformal``. Battery dimension is non-binding (inf) because
CP-RBD has no per-DAG battery budget; the joint coverage diagnostic still
reports delay+energy simultaneous coverage.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List

_REPO = Path(__file__).resolve().parents[3]
for _p in (str(_REPO), str(_REPO / "packages" / "sacra-pf" / "src"),
           str(_REPO / "packages" / "deadline-risk" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bridge  # noqa: E402
from sacra.select.conformal import ConformalModel, Record as SRecord  # noqa: E402


def evaluate_sacra_policy(cell: Dict[str, object], alpha: float = 0.025,
                          n_min: int = 30, s_min_t: float = 0.02,
                          s_min_e: float = 0.005) -> Dict[str, float]:
    """Evaluate SACRA-PF joint admission on the cell's test-split records."""
    recs = cell["records"]
    cal = [r for r in recs if r["idx"] % 2 == 0]
    test = [r for r in recs if r["idx"] % 2 == 1]

    def to_s(r):
        return SRecord(ctx=r["ctx"], t_hat=r["t_hat"], e_hat=r["energy_algo"],
                       t_real=r["t_real"], e_real=r["e_real"],
                       deadline=r["deadline"])

    cal_s = [to_s(r) for r in cal]
    test_s = [to_s(r) for r in test]
    # scales and quantile on disjoint calibration sub-pools (fit_split), so
    # calibration scores stay exchangeable with test scores; test set untouched.
    model = ConformalModel.fit_split(cal_s, alpha=alpha, n_min=n_min,
                                     s_min_t=s_min_t, s_min_e=s_min_e)
    adm = []
    infos = []
    for r in test_s:
        ok, info = model.admit(r.ctx, r.t_hat, r.e_hat, r.deadline,
                               math.inf)
        r.t_bound = info.get("t_bound", math.inf)
        r.e_bound = info.get("e_bound", math.inf)
        adm.append(ok)
        infos.append(info)
    n = len(test_s)
    n_adm = sum(1 for a in adm if a)
    hits = sum(1 for r, a in zip(test_s, adm) if a and r.t_real <= r.deadline)
    cov_flags = [r.covered for r, a, i in zip(test_s, adm, infos)
                 if a and math.isfinite(i.get("t_bound", math.inf))]
    cov_k = sum(1 for c in cov_flags if c == 1)
    out = {
        "R_adm": n_adm / n if n else float("nan"),
        "R_service": hits / n_adm if n_adm else float("nan"),
        "R_miss": 1.0 - hits / n_adm if n_adm else float("nan"),
        "offered": float(n),
        "n_admitted": float(n_adm),
        "q_finite": float(math.isfinite(model.q)),
        "n_cal": float(model.n_cal),
        "cov_joint_admitted": (cov_k / len(cov_flags)
                               if cov_flags else float("nan")),
    }
    return out
