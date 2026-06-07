"""
VEC CO-SC: Joint Computation Offloading and Service Caching
in Vehicular Edge Computing.

A unified Python framework for many-objective optimization of:
    - Energy consumption
    - End-to-end delay
    - Edge server load balance
    - Task completion reliability

Algorithms included:
    - DCMOA  : Dynamic Coevolutionary Multi-Objective Algorithm (evolutionary)
    - MADDPG : Multi-Agent Deep Deterministic Policy Gradient
    - MATD3  : Multi-Agent Twin Delayed DDPG
    - Random Search and NEBS (Nearest-Edge Baseline) for comparison

Reference paper:
    "Joint computation offloading and service caching in VEC via
     a dynamic coevolutionary multiobjective optimization algorithm",
     Expert Systems with Applications (Elsevier), 2025.
"""

__version__ = "2.0.0"
__all__ = [
    "config",
    "env",
    "models",
    "evaluation",
    "algorithms",
    "analysis",
]
