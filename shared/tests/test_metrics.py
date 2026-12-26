"""Unit tests for shared/metrics: canonical metric definitions."""
from __future__ import annotations

from shared.metrics import (MetricResult, admission_rate, cp_rbd_scalar,
                            delay, deadline_risk, energy, global_delay,
                            joint_coverage, joint_coverage_pooled,
                            load_imbalance, queue_congestion,
                            service_rate)


class TestMetricResult:
    def test_to_dict(self):
        m = energy(100.0, 50.0, "CP-RBD", "V489", "cell1", 42)
        d = m.to_dict()
        assert d["name"] == "J_E"
        assert d["value"] == 150.0
        assert d["method"] == "CP-RBD"
        assert d["scenario"] == "V489"
        assert d["cell"] == "cell1"
        assert d["seed"] == 42


class TestPrimaryObjectives:
    def test_energy(self):
        m = energy(100.0, 50.0, "CP-RBD", "V489", "cell1", 42)
        assert m.value == 150.0
        assert m.name == "J_E"

    def test_delay(self):
        m = delay(147.5, "CP-RBD", "V489", "cell1", 42)
        assert m.value == 147.5
        assert m.name == "J_D"

    def test_load_imbalance(self):
        m = load_imbalance([0.5, 1.0, 1.5], "CP-RBD", "V489", "cell1", 42)
        assert m.value == 0.16666666666666666
        assert m.name == "J_B"

    def test_load_imbalance_empty(self):
        m = load_imbalance([], "CP-RBD", "V489", "cell1", 42)
        assert m.value == 0.0

    def test_deadline_risk(self):
        m = deadline_risk(0, 100, "CP-RBD", "V489", "cell1", 42)
        assert m.value == 0.0
        m2 = deadline_risk(5, 100, "CP-RBD", "V489", "cell1", 42)
        assert m2.value == 0.05
        m3 = deadline_risk(0, 0, "CP-RBD", "V489", "cell1", 42)
        assert m3.value == 0.0

    def test_cp_rbd_scalar(self):
        s = cp_rbd_scalar(100.0, 147.5, 2.18, 0.0)
        assert s == 249.68
        s2 = cp_rbd_scalar(100.0, 147.5, 2.18, 0.0,
                           w_energy=2.0, w_risk=10.0)
        assert s2 == 200.0 + 147.5 + 2.18 + 0.0


class TestAdmissionCoverage:
    def test_admission_rate(self):
        m = admission_rate(80, 100, "SACRA-PF", "V489", "cell1", 42)
        assert m.value == 0.8
        assert m.name == "R_adm"
        m2 = admission_rate(0, 0, "SACRA-PF", "V489", "cell1", 42)
        assert m2.value == 0.0

    def test_service_rate(self):
        m = service_rate(75, 80, "SACRA-PF", "V489", "cell1", 42)
        assert m.value == 0.9375
        assert m.name == "R_service"
        m2 = service_rate(0, 0, "SACRA-PF", "V489", "cell1", 42)
        assert m2.value == 0.0

    def test_joint_coverage(self):
        m = joint_coverage([0.98, 0.99, 0.97], "SACRA-PF", "V489", "cell1", 42)
        assert abs(m.value - 0.98) < 1e-9
        assert m.name == "Coverage"

    def test_joint_coverage_pooled(self):
        # Pooled: big cell weighs more than small cells.
        cells = [(98, 100), (1, 2), (0, 1)]
        m = joint_coverage_pooled(cells, "SACRA-PF", "V489", "cell1", 42)
        assert abs(m.value - 99.0 / 103.0) < 1e-9  # 99 covered / 103 total
        assert m.extras["coverage_k"] == 99.0
        assert m.extras["coverage_n"] == 103.0

    def test_joint_coverage_pooled_excludes_empty_cells(self):
        cells = [(98, 100), (0, 0), (1, 1)]
        m = joint_coverage_pooled(cells, "SACRA-PF", "V489", "cell1", 42)
        assert abs(m.value - 99.0 / 101.0) < 1e-9

    def test_joint_coverage_pooled_all_empty(self):
        m = joint_coverage_pooled([(0, 0), (0, 0)], "SACRA-PF", "V489",
                                  "cell1", 42)
        assert m.value != m.value  # NaN
        assert m.name == "Coverage"


class TestVfc:
    def test_global_delay(self):
        m = global_delay(12.5, "VFC-RL", "V20", "cell1", 42)
        assert m.value == 12.5
        assert m.name == "global_delay"

    def test_queue_congestion(self):
        m = queue_congestion(7.0, "VFC-greedy", "V20", "cell1", 42)
        assert m.value == 7.0
        assert m.name == "queue_congestion"
