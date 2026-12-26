"""TT re-tune analysis: demand distributions vs window-capacity gate."""
import csv
import sys

sys.path.insert(0, "/home/z/my-project")
from sacra.config import DEFAULT as CFG

WIN_S = CFG.slow_period * CFG.slot_s
CAPS = {c: c * CFG.mec_f_core_hz * WIN_S for c in (3, 4, 5)}


def total_cycles(path):
    tot = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            tot[int(r["dag_id"])] = tot.get(int(r["dag_id"]), 0.0) + float(r["cycles"])
    return sorted(tot.values())


def pct(v, p):
    return v[min(len(v) - 1, int(p * len(v)))]


for tag, path in [("SYNTH", "data/reference/tasks.csv"),
                  ("REAL", "data/real/tasks.csv")]:
    v = total_cycles(path)
    med, p90, p99 = pct(v, .5), pct(v, .9), pct(v, .99)
    print(f"{tag}: n={len(v)} median={med:.3e} p90={p90:.3e} p99={p99:.3e} max={v[-1]:.3e}")
    for init, supp in [(0.70, 0.60), (0.70, 0.50), (0.50, 0.50), (0.40, 0.40), (0.30, 0.30)]:
        # single-MEC pass = demand <= (init+supp)*F_win on at least one server tier
        ceil3 = (init + supp) * CAPS[3]
        ceil5 = (init + supp) * CAPS[5]
        pass_any = sum(1 for x in v if x <= ceil5) / len(v)
        pass_3core = sum(1 for x in v if x <= ceil3) / len(v)
        print(f"  init={init} supp={supp}: ceiling3={ceil3:.3e} pass3={pass_3core:.3f} "
              f"pass_best5={pass_any:.3f}")
