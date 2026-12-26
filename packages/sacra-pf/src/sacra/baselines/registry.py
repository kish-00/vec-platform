"""Method registry + ablation specifications.

Main method : SACRA-PF (Algorithm 1 + Algorithm 2 lifecycle).
Baselines   : DDPG-TTORA, Robust-TTS, REGAIL, DOMDRL, CoTOP, MORL-TBER,
              EMOTO, Dist-TD3  (all simulator adaptations, same harness).
Ablations   : no-conformal, no-pareto, no-handover, no-two-timescale --
              each is the SACRA-PF pipeline with exactly one component
              disabled, and each runs its OWN full recalibration lifecycle
              (paper protocol: any policy change triggers recalibration).
"""
from .drl import DDPGTTORA, DistributedTD3
from .learners import REGAIL, DOMDRL, MORLTBER
from .heuristics import CoTOP, EMOTO, RobustTTS
from .common import BaselineHarness

BASELINE_METHODS = ["DDPG-TTORA", "Robust-TTS", "REGAIL", "DOMDRL",
                    "CoTOP", "MORL-TBER", "EMOTO", "Dist-TD3"]
ABLATIONS = ["ABL-no-conformal", "ABL-no-pareto", "ABL-no-handover",
             "ABL-no-two-timescale"]
ALL_METHODS = ["SACRA-PF"] + BASELINE_METHODS + ABLATIONS

ABLATION_FLAGS = {
    "ABL-no-conformal": dict(use_conformal=False),
    "ABL-no-pareto": dict(use_pareto=False),
    "ABL-no-handover": dict(allow_handover=False),
    "ABL-no-two-timescale": dict(use_tt=False),
}


def make_baseline(name: str, cfg, seed: int):
    if name == "DDPG-TTORA":
        return DDPGTTORA(cfg, seed)
    if name == "Robust-TTS":
        return RobustTTS(cfg, seed)
    if name == "REGAIL":
        return REGAIL(cfg, seed)
    if name == "DOMDRL":
        return DOMDRL(cfg, seed)
    if name == "CoTOP":
        return CoTOP(cfg, seed)
    if name == "MORL-TBER":
        return MORLTBER(cfg, seed)
    if name == "EMOTO":
        return EMOTO(cfg, seed)
    if name == "Dist-TD3":
        return DistributedTD3(cfg, seed)
    raise ValueError(f"unknown baseline {name}")


def make_baseline_harness(name: str, cfg, net, seed: int) -> BaselineHarness:
    return BaselineHarness(make_baseline(name, cfg, seed), cfg, net, seed + 77)
