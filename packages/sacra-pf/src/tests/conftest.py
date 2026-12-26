"""Pytest bootstrap: make the sacra package importable from tests/.

Works regardless of the invocation directory and in both layouts
(repo: tests/ next to sacra/; package: src/tests/ next to src/sacra/):
    python -m pytest tests -q            (from the root holding sacra/)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = [
    os.path.dirname(HERE),                     # repo layout: <root>/tests
    os.path.dirname(os.path.dirname(HERE)),    # package layout: <pkg>/src/tests
]
for c in CANDIDATES:
    if os.path.isdir(os.path.join(c, "sacra")) and c not in sys.path:
        sys.path.insert(0, c)
