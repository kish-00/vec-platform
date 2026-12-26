"""Ablation variants of the SACRA-PF pipeline.

Each ablation disables exactly one component and runs its OWN Algorithm-2
recalibration lifecycle (so the calibration always reflects the deployed
policy, per the paper's protocol). Implemented as flag sets consumed by
sacra.select.calibration.run_lifecycle.
"""
from ..baselines.registry import ABLATION_FLAGS

__all__ = ["ABLATION_FLAGS", "ablation_summary"]

ABLATION_DESCRIPTIONS = {
    "ABL-no-conformal": "Algorithm 1 with the conformal admission test "
                        "(Eq. 55-56) replaced by the nominal rule "
                        "T_hat <= D and E_hat <= B_usable.",
    "ABL-no-pareto": "Selection skips the non-dominated filter (Eq. 44); the "
                     "augmented Tchebycheff pick (Eq. 45) runs over ALL "
                     "feasible candidates instead of the Pareto front.",
    "ABL-no-handover": "The candidate topology set excludes HANDOVER routes "
                       "(only LOCAL and SINGLE-MEC remain).",
    "ABL-no-two-timescale": "The two-timescale controller is removed: no "
                            "causal reservations (Eq. 60) and no "
                            "supplementary-provisioning gate (Eq. 39-40).",
}


def ablation_summary() -> dict:
    return {k: dict(flags=v, description=ABLATION_DESCRIPTIONS[k])
            for k, v in ABLATION_FLAGS.items()}
