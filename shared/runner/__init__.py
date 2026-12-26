"""Shared experiment runner with deterministic seeding and checkpoint/resume."""

from .runner import CellResult, Runner, _coerce_metrics, _slug, _slug_with_hash

__all__ = ["Runner", "CellResult", "_coerce_metrics", "_slug", "_slug_with_hash"]

__version__ = "1.0.0"
