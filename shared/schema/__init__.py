"""Shared ingestion schema + validator (zero-dependency: csv + json + numpy).

V1–V11 dataset contract shared by ``cp-rbd``, ``sacra-pf``, and
``vfc-offloading-rl``. A dataset that validates here loads with zero code
changes into any package.

Tables: dags, tasks, edges, mobility (+ meta.json).
"""

from .schema import (Dataset, DatasetError, load, REQUIRED_FILES,
                     SCHEMA_VERSION, TABLE_COLUMNS)

__all__ = ["Dataset", "DatasetError", "load", "SCHEMA_VERSION",
           "TABLE_COLUMNS", "REQUIRED_FILES"]

__version__ = "1.0.0"
