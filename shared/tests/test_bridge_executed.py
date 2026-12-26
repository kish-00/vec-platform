"""Regression tests for ``_executed`` cost accounting in
``packages/deadline-risk/src/bridge.py``.

Executed makespan/energy must use like-for-like *realised* quantities on both
branches: the conformal record's ``t_real``/``e_real`` when a DAG is admitted,
and the recorded local-fallback values when it is rejected. Previously the
admitted branch took the fresh-draw ``t_real`` while the rejected branch took
the predicted ``mk_local``, so ``j_d_mean`` compared realised against predicted.
See issue #24.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
for _p in (str(_REPO), str(_REPO / "packages" / "cp-rbd" / "src"),
           str(_REPO / "packages" / "deadline-risk" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bridge  # noqa: E402


def _rec(idx, t_real, e_real, mk_local, energy_local):
    return {"idx": idx, "slot": 0, "v": idx, "ctx": 0,
            "t_hat": t_real, "mu": t_real, "sigma": 0.0, "t_real": t_real,
            "deadline": 1.0, "energy_algo": 0.0, "e_real": e_real,
            "mk_local": mk_local, "energy_local": energy_local}


def test_executed_uses_like_for_like_costs():
    rec = _rec(0, t_real=2.0, e_real=7.0, mk_local=5.0, energy_local=3.0)
    # admitted -> realised algo execution
    assert bridge._executed(rec, True) == (2.0, 7.0)
    # rejected -> realised local fallback (not the predicted mk_local)
    assert bridge._executed(rec, False) == (5.0, 3.0)
