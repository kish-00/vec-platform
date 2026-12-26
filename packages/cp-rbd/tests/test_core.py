"""Unit tests for CP-RBD's core data structures (``src/task.py``) and DAG
generation (``src/dag_generator.py``).

These are cheap, deterministic checks of the contract the optimizer relies on:
topological ordering, parent/entry/exit bookkeeping, and generator sanity.
"""
from __future__ import annotations

import numpy as np
import pytest

from config import ALGORITHMS, SimConfig
from dag_generator import generate_dag
from task import DAG, Solution, Subtask


def _linear_dag() -> DAG:
    """0 -> 1 -> 2 with consistent parent/child links."""
    s = [Subtask(sid=i, C=1.0, D_in=1.0, D_out=1.0) for i in range(3)]
    s[0].children = [1]
    s[1].parents = [0]
    s[1].children = [2]
    s[2].parents = [1]
    return DAG(vid=0, dag_id=0, subtasks=s, T_max=10.0,
               edges=[(0, 1), (1, 2)])


class TestDAGStructure:
    def test_N_matches_subtask_count(self):
        assert _linear_dag().N == 3

    def test_topological_order_respects_edges(self):
        dag = _linear_dag()
        order = dag.topological_order()
        assert sorted(order) == [0, 1, 2]
        pos = {node: i for i, node in enumerate(order)}
        for u, v in dag.edges:
            assert pos[u] < pos[v]

    def test_topological_order_is_memoized(self):
        dag = _linear_dag()
        first = dag.topological_order()
        assert dag._topo is first  # cached, same object
        assert dag.topological_order() is first

    def test_entry_and_exit_nodes(self):
        dag = _linear_dag()
        assert dag.entry_nodes() == [0]
        assert dag.exit_nodes() == [2]

    def test_parents_of(self):
        dag = _linear_dag()
        assert dag.parents_of(0) == []
        assert dag.parents_of(1) == [0]
        assert dag.parents_of(2) == [1]

    def test_cycle_raises_value_error(self):
        s = [Subtask(sid=i, C=1.0, D_in=1.0, D_out=1.0) for i in range(2)]
        s[0].children = [1]
        s[0].parents = [1]
        s[1].children = [0]
        s[1].parents = [0]
        dag = DAG(vid=0, dag_id=0, subtasks=s, T_max=1.0, edges=[(0, 1), (1, 0)])
        with pytest.raises(ValueError):
            dag.topological_order()


class TestSolutionObjective:
    def test_objective_tuple_shape_and_values(self):
        dag = _linear_dag()
        x = np.array([0, 3, 3], dtype=int)
        sol = Solution(
            dag=dag,
            x=x,
            f=np.ones(3), P=np.ones(3), B=np.ones(3),
            service_times=np.ones(3),
            start_times=np.zeros(3),
            finish_times=np.ones(3),
            makespan_mean=2.5,
            energy=7.0,
            deadline_violation=0.1,
        )
        energy, delay, offloads, risk = sol.objective_tuple()
        assert (energy, delay, risk) == (7.0, 2.5, 0.1)
        assert offloads == 2.0  # two nodes placed off-local


class TestDAGGenerator:
    def test_generated_dag_is_well_formed(self):
        cfg = SimConfig(V=4, R=2)
        rng = np.random.default_rng(0)
        dag = generate_dag(cfg, vid=0, dag_id=0, rng=rng, N=8)
        # topological order exists (no cycles) and covers every node exactly once
        order = dag.topological_order()
        assert sorted(order) == list(range(dag.N))
        # every child edge is mirrored by a parent reference
        for i, st in enumerate(dag.subtasks):
            for j in st.children:
                assert i in dag.subtasks[j].parents
        assert dag.T_max > 0

    def test_generation_is_seed_deterministic(self):
        cfg = SimConfig(V=4, R=2)
        a = generate_dag(cfg, vid=0, dag_id=0, rng=np.random.default_rng(42), N=10)
        b = generate_dag(cfg, vid=0, dag_id=0, rng=np.random.default_rng(42), N=10)
        assert [st.C for st in a.subtasks] == [st.C for st in b.subtasks]
        assert a.edges == b.edges


def test_seven_algorithms_registered():
    assert len(ALGORITHMS) == 7
    assert "CP-RBD" in ALGORITHMS
    assert len(set(ALGORITHMS)) == len(ALGORITHMS)
