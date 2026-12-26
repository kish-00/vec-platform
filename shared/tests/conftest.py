"""Ensure repository root is on sys.path so `import shared` works."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # shared/tests/ -> repo root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
