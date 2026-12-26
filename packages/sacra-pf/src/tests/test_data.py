"""Phase 4 checkpoint tests: schema validation + ingestion + synthetic set."""
import os
import shutil
import numpy as np
import pytest

from sacra.config import DEFAULT
from sacra.data.schema import validate_dir, SchemaError, Dataset
from sacra.data.ingest import load_workflows, EpisodeSampler

def _find_root():
    """Locate the directory containing data/reference, robust to both the
    repo layout (tests/ at root) and the packaged layout (src/tests/)."""
    p = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        p = os.path.dirname(p)
        if os.path.exists(os.path.join(p, "data", "reference", "dags.csv")):
            return p
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


ROOT = _find_root()
REF = os.path.join(ROOT, "data", "reference")

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(REF, "dags.csv")),
    reason="reference dataset not generated yet")


def test_reference_dataset_validates():
    ds = validate_dir(REF, n_vehicles_expected=150)
    assert ds.n_dags == 2000
    assert len(ds.tasks) > 2000 * 6
    assert any("V10" in r for r in ds.report)


def test_workflows_roundtrip():
    ds = validate_dir(REF, n_vehicles_expected=150)
    wfs = load_workflows(ds, max_arrival=DEFAULT.horizon_slots * DEFAULT.slot_s)
    assert len(wfs) > 500
    wf = wfs[0]
    assert wf.n_tasks == len(wf.tasks)
    assert all(wf.tasks[k].cycles > 0 for k in wf.topo)
    assert wf.deadline_rel > 0
    pos = {t: i for i, t in enumerate(wf.topo)}
    for i, j in wf.edges:
        assert pos[i] < pos[j]


def test_episode_sampler_deterministic_and_paired():
    ds = validate_dir(REF, n_vehicles_expected=150)
    s = EpisodeSampler(ds, DEFAULT)
    r1 = np.random.default_rng(42)
    r2 = np.random.default_rng(42)
    a = s.sample_episode(60, r1)
    b = s.sample_episode(60, r2)
    assert len(a) == len(b) and len(a) > 0
    for x, y in zip(a, b):
        assert x.vehicle_id == y.vehicle_id
        assert x.arrival == pytest.approx(y.arrival)
    big = s.sample_episode(150, np.random.default_rng(1))
    small = s.sample_episode(30, np.random.default_rng(1))
    assert all(w.vehicle_id < 30 for w in small)
    assert len(big) > len(small)


def test_schema_rejects_bad_columns(tmp_path):
    shutil.copytree(REF, tmp_path / "ds")
    p = tmp_path / "ds" / "dags.csv"
    lines = open(p).read().splitlines()
    lines[0] = "dag_id,veh,arrival_time_s,deadline_s,n_tasks"   # bad header
    open(p, "w").write("\n".join(lines))
    with pytest.raises(SchemaError) as ei:
        validate_dir(str(tmp_path / "ds"), n_vehicles_expected=150)
    assert "[V2]" in str(ei.value)


def test_schema_rejects_cycle(tmp_path):
    shutil.copytree(REF, tmp_path / "ds")
    p = tmp_path / "ds" / "edges.csv"
    lines = open(p).read().splitlines()
    first = lines[1].split(",")
    lines.append(f"{first[0]},{first[2]},{first[1]}")   # reverse edge -> cycle
    open(p, "w").write("\n".join(lines))
    with pytest.raises(SchemaError) as ei:
        validate_dir(str(tmp_path / "ds"), n_vehicles_expected=150)
    assert "[V10]" in str(ei.value)
