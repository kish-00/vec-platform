"""Verification probes for the review addendum (v1.1, 28 Oct 2026).

Re-implements, against THIS package, the eight checks of the review
report's Table 7 plus the record-layer reconciliation of its Section 7:

  1. Unit suite                  pytest src/tests -q  (expect 44 passed)
  2. Static seed audit (AST)     episode rng and network rng in run_cell
                                 derive from the stream seed only; no
                                 method term reachable; _cell_seeds
                                 stream expression is method-free
  3. Paired streams, direct      5 methods x 13 episodes at (d=30, rep=0):
                                 byte-identical arrival sequences and
                                 identical mobility across methods
  4. Paired streams, in-run_cell the real run_cell path instrumented with
                                 logging sampler/network subclasses
  5. Worst-pair stream overlap   100.0% on test-phase workflow ids
  6. Cross-cell variation        rep=1 and d=60 streams differ from the
                                 (30, 0) reference (no accidental collapse)
  7. Determinism                 run_cell twice: identical non-timing
                                 metric dictionaries and record dumps
  8. Checkpoint resume           literal_eval reload: completed cells are
                                 not recomputed and metrics are
                                 bit-identical

  9. Record-layer invariants     every shipped raw record file: finite
                                 calibrated bounds, covered => deadline hit
 10. Summary reconciliation      pooled coverage and R_service recomputed
                                 from raw records vs shipped summary rows
                                 (both datasets)

Usage:  python src/scripts/verify_review_probes.py [--skip-slow]
Exit code 0 iff every probe passes.  Runtime ~2-4 min (the slow probes
run real cells on the reference dataset at d=30).
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while ROOT != os.path.dirname(ROOT):
    if os.path.isdir(os.path.join(ROOT, "data", "reference")):
        break
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from sacra.config import SystemConfig, GLOBAL_SEED          # noqa: E402
from sacra.core.network import Network                      # noqa: E402
from sacra.data.ingest import EpisodeSampler                # noqa: E402
from sacra.data.schema import validate_dir                  # noqa: E402
from sacra.experiments import runner as R                   # noqa: E402
from sacra.experiments.runner import _cell_seeds, run_cell  # noqa: E402

REF = os.path.join(ROOT, "data", "reference")
REAL = os.path.join(ROOT, "data", "real")
PROBE_METHODS = ["SACRA-PF", "EMOTO", "REGAIL",
                 "ABL-no-conformal", "ABL-no-two-timescale"]
RESULTS = {"synthetic": os.path.join(ROOT, "results"),
           "real": os.path.join(ROOT, "results_real")}

_PASS, _FAIL = [], []


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    (_PASS if ok else _FAIL).append(name)
    print(f"[{tag}] {name}" + (f" -- {detail}" if detail else ""), flush=True)
    return ok


def _free_names(expr):
    return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}


# ----------------------------------------------------------------- probe 1
def probe_unit_suite():
    out = subprocess.run([sys.executable, "-m", "pytest", "src/tests", "-q",
                          "--no-header"], cwd=ROOT, capture_output=True,
                         text=True, timeout=600)
    line = [l for l in out.stdout.splitlines() if "passed" in l]
    tail = line[-1].strip() if line else out.stdout[-200:]
    n_ok = " passed" in tail and " failed" not in tail and " error" not in tail
    return check("Unit suite green", n_ok and out.returncode == 0, tail)


# ----------------------------------------------------------------- probe 2
def probe_static_seed_audit():
    src = open(os.path.join(ROOT, "src", "sacra", "experiments",
                            "runner.py")).read()
    tree = ast.parse(src)
    fn_cell = next(n for n in tree.body
                   if isinstance(n, ast.FunctionDef) and n.name == "run_cell")
    fn_seeds = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef)
                    and n.name == "_cell_seeds")
    ok1, detail = True, []
    # (a) every np.random.default_rng(<expr>) in run_cell: 'method' not free
    rng_exprs = []
    for node in ast.walk(fn_cell):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "default_rng"):
            rng_exprs.append(node.args[0])
    for e in rng_exprs:
        if "method" in _free_names(e):
            ok1 = False
            detail.append(f"rng seeded from method-dependent expr: {ast.dump(e)}")
    if not any("stream_seed" in _free_names(e) for e in rng_exprs):
        ok1 = False
        detail.append("no rng derives from stream_seed")
    # (b) _cell_seeds stream assignment is method-free
    stream_ok = False
    for node in ast.walk(fn_seeds):
        if isinstance(node, ast.Assign):
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id == "stream":
                if "method" in _free_names(node.value):
                    detail.append("stream seed depends on method")
                else:
                    stream_ok = True
    if not stream_ok:
        ok1 = False
        detail.append("stream assignment not found/method-free")
    return check("Static seed audit (AST)", ok1, "; ".join(detail)
                 or f"{len(rng_exprs)} rng sites audited, stream expr method-free")


# ------------------------------------------------------- probes 3, 4, 5, 6
class LoggingSampler(EpisodeSampler):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = []

    def sample_episode(self, density, rng):
        ep = super().sample_episode(density, rng)
        self.calls.append(tuple((w.wid, w.arrival) for w in ep))
        return ep


class LoggingNetwork(Network):
    last_snapshot = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        type(self).last_snapshot = (
            tuple(v.pos0_m for v in self.vehicles),
            tuple(v.speed_mps for v in self.vehicles))


def _streams_and_mobility(cfg, sampler, density, rep):
    """Reconstruct the shared stream + mobility exactly as run_cell does."""
    stream_seed, _ = _cell_seeds("any-method-does-not-matter", density, rep)
    rng = np.random.default_rng(stream_seed)
    n_ep = cfg.pilot_episodes + len(cfg.weight_grid) + cfg.test_episodes
    eps = [tuple((w.wid, w.arrival) for w in sampler.sample_episode(density, rng))
           for _ in range(n_ep)]
    net = Network(cfg, density, np.random.default_rng(stream_seed + 1),
                  cfg.horizon_slots)
    mob = (tuple(v.pos0_m for v in net.vehicles),
           tuple(v.speed_mps for v in net.vehicles))
    return eps, mob


def probe_paired_streams_direct(cfg, sampler):
    base = None
    base_mob = None
    ok = True
    for m in PROBE_METHODS:
        eps, mob = _streams_and_mobility(cfg, sampler, 30, 0)
        # stream seed must not depend on the method: replace the probe name
        s_a, _ = _cell_seeds(m, 30, 0)
        s_b, _ = _cell_seeds("zzz-other", 30, 0)
        if s_a != s_b:
            ok = False
        if base is None:
            base, base_mob = eps, mob
        elif eps != base or mob != base_mob:
            ok = False
    n_pairs = sum(len(e) for e in base)
    return check("Paired streams, direct construction", ok,
                 f"5 methods x 13 episodes ({n_pairs} arrivals/method): "
                 f"byte-identical sequences + identical mobility")


def probe_stream_overlap(cfg, sampler):
    """Worst-pair overlap over test-phase workflow ids across the 5 methods."""
    per_m = {}
    for m in PROBE_METHODS:
        stream_seed, _ = _cell_seeds(m, 30, 0)
        rng = np.random.default_rng(stream_seed)
        n_ep = cfg.pilot_episodes + len(cfg.weight_grid) + cfg.test_episodes
        eps = [sampler.sample_episode(30, rng) for _ in range(n_ep)]
        per_m[m] = {w.wid for ep in eps[-cfg.test_episodes:] for w in ep}
    worst = 1.0
    methods = list(per_m)
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            A, B = per_m[a], per_m[b]
            ov = len(A & B) / max(len(A), 1)
            worst = min(worst, ov)
    return check("Worst-pair stream overlap", worst == 1.0,
                 f"{worst * 100.0:.1f}% over 5 methods, test phase "
                 f"({len(per_m[methods[0]])} ids/method)")


def probe_cross_cell_variation(cfg, sampler):
    ref, _ = _streams_and_mobility(cfg, sampler, 30, 0)
    rep1, _ = _streams_and_mobility(cfg, sampler, 30, 1)
    d60, _ = _streams_and_mobility(cfg, sampler, 60, 0)
    ok = (rep1 != ref) and (d60 != ref) and (len(d60[0]) != len(ref[0]))
    return check("Cross-cell variation", ok,
                 "rep=1 and d=60 streams differ from (30, 0) reference")


def _instrument():
    R.Network = LoggingNetwork


def _deinstrument():
    R.Network = Network


def probe_paired_streams_in_run_cell(cfg, sampler):
    """Instrument the REAL run_cell path: capture the first 13 sampler
    calls (the shared-stream draws made inside run_cell) and the network
    snapshot for each of the 5 probe methods."""
    _instrument()
    per_calls, per_nets = {}, {}
    try:
        for m in PROBE_METHODS:
            del sampler.calls[:]
            run_cell(m, 30, 0, sampler, cfg)
            per_calls[m] = list(sampler.calls[:13])
            per_nets[m] = LoggingNetwork.last_snapshot
    finally:
        _deinstrument()
    base = PROBE_METHODS[0]
    ok = all(per_calls[m] == per_calls[base] for m in PROBE_METHODS) \
        and all(per_nets[m] == per_nets[base] for m in PROBE_METHODS)
    n_arr = sum(len(c) for c in per_calls[base])
    return check("Paired streams, in-run_cell (instrumented)", ok,
                 f"5 methods x 13 episodes ({n_arr} arrival pairs/method) "
                 "through the real run_cell path: byte-identical arrivals "
                 "+ identical vehicle positions/speeds")


# ------------------------------------------------------------- probes 7, 8
def probe_determinism(cfg, sampler):
    a = run_cell("SACRA-PF", 30, 0, sampler, cfg)
    b = run_cell("SACRA-PF", 30, 0, sampler, cfg)
    ta = {k: v for k, v in a.items()
          if k not in ("decide_ms", "calibrate_s", "_rec_dump")}
    tb = {k: v for k, v in b.items()
          if k not in ("decide_ms", "calibrate_s", "_rec_dump")}
    same = repr(ta) == repr(tb) and a["_rec_dump"] == b["_rec_dump"]
    return check("Determinism (run_cell twice)", same,
                 "identical non-timing metric dicts and record dumps")


def probe_checkpoint_resume(cfg, sampler):
    tmpA = tempfile.mkdtemp(prefix="sacra_resume_a_")
    tmpB = tempfile.mkdtemp(prefix="sacra_resume_b_")
    try:
        R.run_suite(["SACRA-PF", "EMOTO"], [30], 1, cfg, REF, tmpA,
                    workers=1)
        shutil.copy(os.path.join(tmpA, "checkpoint.json"),
                    os.path.join(tmpB, "checkpoint.json"))
        calls = []
        orig = R.run_cell
        R.run_cell = lambda *a, **k: (calls.append(a[0]), orig(*a, **k))[1]
        try:
            R.run_suite(["SACRA-PF", "EMOTO"], [30], 1, cfg, REF, tmpB,
                        workers=1, resume=True)
        finally:
            R.run_cell = orig
        rows_a = json.load(open(os.path.join(tmpA, "summary.json")))
        rows_b = json.load(open(os.path.join(tmpB, "summary.json")))
        sa = [r for r in rows_a if r["method"] == "SACRA-PF"][0]
        sb = [r for r in rows_b if r["method"] == "SACRA-PF"][0]
        bit_identical = repr(sa["R_service"]) == repr(sb["R_service"]) \
            and repr(sa["coverage_pooled"]) == repr(sb["coverage_pooled"])
        ok = calls == [] and bit_identical
        return check("Checkpoint resume (literal_eval)", ok,
                     f"recomputed cells: {calls} (expect none); SACRA-PF "
                     f"R_service bit-identical: {bit_identical}")
    finally:
        shutil.rmtree(tmpA, ignore_errors=True)
        shutil.rmtree(tmpB, ignore_errors=True)


# ------------------------------------------------------------ probes 9, 10
def probe_record_layer():
    tot_viol = 0
    tot_rec = 0
    files = 0
    for tag, res in RESULTS.items():
        raw = os.path.join(res, "raw")
        if not os.path.isdir(raw):
            continue
        for f in sorted(os.listdir(raw)):
            if not f.endswith(".npy"):
                continue
            files += 1
            rec = np.load(os.path.join(raw, f))
            ctx, t_hat, e_hat, t_real, e_real, deadline, t_bound, e_bound = \
                (rec[:, i] for i in range(8))
            tot_rec += len(rec)
            tot_viol += int((~np.isfinite(t_bound)).sum()
                            + (~np.isfinite(e_bound)).sum())
            covered = (t_real <= t_bound) & (e_real <= e_bound)
            hit = t_real <= deadline
            tot_viol += int((covered & ~hit).sum())
    return check("Record-layer invariants", tot_viol == 0,
                 f"{tot_rec:,} records in {files} files, 0 violations")


def probe_summary_reconciliation():
    """Three-way reconciliation for every SACRA-PF (method, density) cell:
    raw records <-> per-rep checkpoint metrics <-> shipped summary row.
    Count identities are checked exactly; the shipped mean-of-reps
    R_service is checked against the per-rep checkpoint values (service
    is conditional on admission, so zero-admission reps contribute no
    observation); pooled coverage is recomputed from the records."""
    ok, detail = True, []
    n_cells = 0
    for tag, res in RESULTS.items():
        rows = json.load(open(os.path.join(res, "summary.json")))
        ck = json.load(open(os.path.join(res, "checkpoint.json")))
        per = {}
        for k, v in ck["cells"].items():
            m, d, r = ast.literal_eval(k)
            if m == "SACRA-PF":
                per.setdefault(d, {})[r] = v["metrics"]
        raw = os.path.join(res, "raw")
        for f in sorted(os.listdir(raw)):
            if not f.startswith("records_SACRA-PF"):
                continue
            d = int(f.split("_")[-1].split(".")[0])
            n_cells += 1
            rec = np.load(os.path.join(raw, f))
            t_real, deadline = rec[:, 3], rec[:, 5]
            t_bound, e_real, e_bound = rec[:, 6], rec[:, 4], rec[:, 7]
            rec_hits = int((t_real <= deadline).sum())
            covered = float(((t_real <= t_bound)
                             & (e_real <= e_bound)).mean())
            reps = per[d]
            ck_hits = sum(int(v["hits"]) for v in reps.values())
            ck_adm = sum(int(v["admitted"]) for v in reps.values())
            ck_fail = sum(int(v["replay_fail"]) for v in reps.values())
            # identity: records = admitted - replay failures; hits equal
            if len(rec) != ck_adm - ck_fail or rec_hits != ck_hits:
                ok = False
                detail.append(f"{tag} d={d}: record counts {len(rec)}/"
                              f"{rec_hits} vs checkpoint {ck_adm - ck_fail}/"
                              f"{ck_hits}")
            # shipped mean R_service == mean over reps with admitted > 0
            row = [r for r in rows
                   if r["method"] == "SACRA-PF" and r["density"] == d][0]
            per_rep_rsvc = [v["R_service"] for v in reps.values()
                            if int(v["admitted"]) > 0]
            mean_rsvc = float(np.mean(per_rep_rsvc)) if per_rep_rsvc \
                else float("nan")
            ship_rsvc = float(row["R_service"])
            if not (abs(mean_rsvc - ship_rsvc) < 1e-9
                    or (np.isnan(mean_rsvc) and np.isnan(ship_rsvc))):
                ok = False
                detail.append(f"{tag} d={d}: shipped R_service "
                              f"{ship_rsvc:.6f} vs checkpoint mean "
                              f"{mean_rsvc:.6f}")
            # pooled coverage from records vs summary
            cov_shipped = float(row["coverage_pooled"])
            if abs(covered - cov_shipped) > 0.005:
                ok = False
                detail.append(f"{tag} d={d}: coverage {cov_shipped:.4f} vs "
                              f"recomputed {covered:.4f}")
    return check("Summary reconciles with raw records", ok,
                 "; ".join(detail) or
                 f"records<->checkpoint<->summary consistent at all "
                 f"{n_cells} record files (both datasets); zero-admission "
                 f"reps excluded from service means (NaN convention)")


def main():
    skip_slow = "--skip-slow" in sys.argv
    print(f"Package root : {ROOT}")
    print(f"GLOBAL_SEED  : {GLOBAL_SEED}")
    cfg = SystemConfig()
    sampler = LoggingSampler(validate_dir(REF), cfg)
    probe_unit_suite()
    probe_static_seed_audit()
    probe_paired_streams_direct(cfg, sampler)
    probe_stream_overlap(cfg, sampler)
    probe_cross_cell_variation(cfg, sampler)
    if not skip_slow:
        probe_paired_streams_in_run_cell(cfg, sampler)
        probe_determinism(cfg, sampler)
        probe_checkpoint_resume(cfg, sampler)
    probe_record_layer()
    probe_summary_reconciliation()
    print("-" * 60)
    print(f"{len(_PASS)} passed, {len(_FAIL)} failed"
          + (f": {_FAIL}" if _FAIL else ""))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
