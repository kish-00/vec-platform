"""Candidate topology enumeration (paper §III-E, Eq. 4).

Three route families:
  LOCAL        z_k = 0 for all k                         (all tasks on vehicle)
  SINGLE_MEC   z_k = 1 for all k, executed on server m   (upload barrier first)
  HANDOVER     phase 0 on vehicle, phase 1 on server m, one global barrier cut
               at a depth-level boundary; z in {0,1}, z_j >= z_i on every edge
               (Eq. 4), barrier = all phase-0 tasks complete before any phase-1
               task starts (global-barrier semantics).

Global-barrier semantics + layered DAGs (edges go strictly upward in depth)
make the phase assignment z_j >= z_i structural: a cut after depth level Lgives
z = 0 for depth <= cut, z = 1 above, so no edge can violate Eq. (4). This is
asserted in z_vector().
"""
from dataclasses import dataclass

from .dag import Workflow
from .network import Network

KIND_LOCAL = 0
KIND_MEC = 1
KIND_HAND = 2
KIND_NAMES = {KIND_LOCAL: "LOCAL", KIND_MEC: "MEC", KIND_HAND: "HAND"}


@dataclass(frozen=True)
class Topology:
    kind: int
    m: int = -1            # serving MEC server (KIND_MEC / KIND_HAND)
    cut_level: int = -1    # barrier cut AFTER this depth level (KIND_HAND)

    @property
    def name(self) -> str:
        if self.kind == KIND_LOCAL:
            return "LOCAL"
        if self.kind == KIND_MEC:
            return f"MEC[{self.m}]"
        return f"HAND[{self.m}|cut{self.cut_level}]"


def z_vector(wf: Workflow, topo: Topology) -> dict:
    """Phase assignment z per task; validates Eq.(4) on every DAG edge."""
    if topo.kind == KIND_LOCAL:
        z = {t: 0 for t in wf.topo}
    elif topo.kind == KIND_MEC:
        z = {t: 1 for t in wf.topo}
    else:
        z = {t: (0 if wf.depths[t] <= topo.cut_level else 1) for t in wf.topo}
    for i, j in wf.edges:                       # Eq. (4): z_j >= z_i
        assert z[j] >= z[i], f"Eq.(4) violated on edge {i}->{j}"
    return z


def enumerate_topologies(wf: Workflow, net: Network, max_cuts: int = 2) -> list:
    """Candidate route set for one workflow.

    Pruning before scheduling (cheap checks only):
      - servers with no contact window at all are dropped for MEC/HAND routes;
      - LOCAL always present.
    """
    cands = [Topology(KIND_LOCAL)]
    for s in net.servers:
        if not net.has_window(wf.vehicle_id, s.sid):
            continue
        cands.append(Topology(KIND_MEC, m=s.sid))
    levels = wf.level_lists()
    n_cuts = min(max_cuts, max(0, len(levels) - 1))
    for cut in range(n_cuts):                    # barrier after depth level `cut`
        for s in net.servers:
            if not net.has_window(wf.vehicle_id, s.sid):
                continue
            cands.append(Topology(KIND_HAND, m=s.sid, cut_level=cut))
    return cands
