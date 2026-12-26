"""Shared cross-cutting infrastructure for the VEC Research Platform.

Subpackages:
    shared.schema   - V1-V11 dataset contract + validator
    shared.runner   - deterministic experiment runner with checkpoint/resume
    shared.harness  - unified comparison harness
    shared.metrics  - canonical metric definitions

Importable from any package when the repository root is on ``sys.path`` (or
when the repo is installed editable). Each package runner should add the repo
root to ``sys.path`` before importing ``shared``.
"""
from .metrics import __version__ as _metrics_version  # noqa: F401
from .runner import __version__ as _runner_version  # noqa: F401

__version__ = "1.0.0"

__all__ = ["__version__"]
