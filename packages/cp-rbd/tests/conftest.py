"""Put CP-RBD's flat ``src/`` modules (config, task, optimizer, ...) on sys.path.

CP-RBD is not an installed package: its entry points add ``src/`` to
``sys.path`` themselves. Mirror that here so tests can ``import task`` etc.
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"  # tests/ -> cp-rbd/ -> src/
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
