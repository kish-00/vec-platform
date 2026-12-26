"""Build the SACRA-PF Developer Documentation body PDF (ReportLab).

Chapter map (Step 3.5 numbering plan):
  cover(-) -> toc(-) -> 1 Repository Layout / 2 Installation & Quick Start /
  3 Dataset Schema & Ingestion / 4 Core Simulation Modules /
  5 Selection & Calibration Stack / 6 Baselines & Ablations /
  7 Experiment Runner & Outputs / 8 Test Suite / 9 Extension Guide /
  10 Performance Notes
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pdf_common import (S, PageBreak, bullet, build_doc, callout_row,
                        code_block, figure_block, h1_block, heading, para,
                        table_block, toc_page)

def _find_root():
    """Walk up to the directory holding data/reference (works for the repo
    layout scripts/ at root AND the packaged layout src/scripts/)."""
    p = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        p = os.path.dirname(p)
        if os.path.exists(os.path.join(p, "data", "reference", "dags.csv")):
            return p
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


ROOT = _find_root()
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "body_developer.pdf")

story = []
story += toc_page()
story.append(PageBreak())

# ══ 1. REPOSITORY LAYOUT ══════════════════════════════════════════════════
story += h1_block("1. Repository Layout", para(
    "The repository is a pure-Python research package with a flat, "
    "single-responsibility module structure: every file implements one "
    "paper component and is individually unit-tested. There are no heavy "
    "framework dependencies \u2014 the entire simulation, selection, and "
    "calibration stack runs on NumPy alone (version 2.1.x), which keeps "
    "the environment portable to edge hardware and makes the determinism "
    "guarantees of Section 7 straightforward to enforce. Data flows in "
    "one direction: a validated dataset feeds the episode sampler, which "
    "feeds either the SACRA lifecycle (selection stack) or the baseline "
    "harness, and the experiment runner aggregates everything into "
    "versioned CSV/JSON artifacts."))
story += table_block(
    "Module map",
    [["Path", "Responsibility", "Key paper items"],
     ["sacra/config.py", "SystemConfig dataclass; every tunable in one place",
      "all equation constants"],
     ["sacra/core/dag.py", "Workflow/Task dataclasses, topo sort, critical path",
      "Eq. 4 phases, deadline slack"],
     ["sacra/core/network.py", "Ring road, servers, vehicles, contact windows",
      "Eq. 26a\u2013d window checks"],
     ["sacra/core/primitives.py", "Rate, delay, energy, battery primitives",
      "Eq. 5, 7, 15\u201318, 20"],
     ["sacra/core/topology.py", "Topology enumeration + phase vector",
      "Eq. 4 assertion, route kinds"],
     ["sacra/core/scheduler.py", "CorePool non-preemptive insertion scheduler",
      "Eq. 10 scan-then-insert"],
     ["sacra/core/evaluate.py", "EpisodeState, realized replay with rollback",
      "Eq. 11 transfer, Eq. 13/25 handover"],
     ["sacra/select/pareto.py", "Non-dominated front + Tchebycheff pick",
      "Eq. 44, 45"],
     ["sacra/select/conformal.py", "MAD scales, scores, quantile, bounds, admit",
      "Eq. 48\u201356"],
     ["sacra/select/two_timescale.py", "EMA reservations, gate, provisioning",
      "Eq. 60, 39\u201340"],
     ["sacra/select/policy.py", "Algorithm 1 decision + record emission",
      "Algorithm 1"],
     ["sacra/select/calibration.py", "Algorithm 2 lifecycle orchestration",
      "Algorithm 2"],
     ["sacra/baselines/*", "Fair harness + 8 disclosed adaptations",
      "registry, learners"],
     ["sacra/ablations/ablations.py", "4 ablation lifecycles via flag dicts",
      "Section 9 of Technical Doc"],
     ["sacra/data/*", "Schema validation, synthetic generator, ingestion",
      "V1\u2013V11 contract"],
     ["sacra/experiments/*", "Metrics (Wilson CIs) + deterministic runner",
      "cell seeds, resume"]],
    [0.26, 0.46, 0.28],
    "Table 1.1 - Repository map. Each module's docstring cites the paper "
    "equations it implements; tests pin the behaviour.")
story.append(para(
    "Supporting directories hold artifacts rather than code. data/reference/ "
    "contains the synthetic schema-conformant dataset (2,000 DAG records, "
    "13,949 tasks, 14,930 edges, 3,750 mobility rows) plus a meta.json that "
    "documents drop-in replacement of individual files. results/ receives "
    "the runner's summary.csv, summary.json, per-density SACRA record dumps "
    "under raw/, and a checkpoint.json that makes every run resumable. "
    "figures/ holds the seven publication PNGs; scripts/ holds the "
    "executable entry points and the PDF build pipeline that produced the "
    "document you are reading."))

# ══ 2. INSTALLATION AND QUICK START ═══════════════════════════════════════
story += h1_block("2. Installation and Quick Start", para(
    "The stack targets Python 3.12 with NumPy, pytest, matplotlib (figures "
    "only), and ReportLab (documentation only) \u2014 the simulation core "
    "itself needs nothing beyond NumPy. Clone or copy the repository, "
    "install the requirements, and verify with the unit suite; a clean "
    "checkout passes all 45 tests in under three seconds on two cores. "
    "The commands below reproduce the entire artifact chain from data "
    "generation through documentation figures, in that order, because "
    "each stage consumes the previous stage's outputs."))
story.append(code_block(
    "# environment\n"
    "pip install numpy pytest matplotlib reportlab\n"
    "\n"
    "# 1. verify the build (45 tests, ~3 s)\n"
    "python -m pytest tests/ -q\n"
    "\n"
    "# 2. regenerate the synthetic reference dataset (seeded)\n"
    "python scripts/generate_reference_dataset.py\n"
    "\n"
    "# 3. smoke the suite (1 density, 2 reps, 4 methods, ~1 min)\n"
    "python scripts/run_experiments.py --quick\n"
    "\n"
    "# 4. full protocol: 13 methods x 5 densities x 30 reps\n"
    "python scripts/run_experiments.py --workers 8\n"
    "python scripts/run_experiments.py --resume   # continue after a stop\n"
    "\n"
    "# 5. publication figures + summary rebuild\n"
    "python scripts/make_figures.py\n"
    "python scripts/reaggregate.py"))
story.append(para(
    "Two runner flags deserve emphasis. --resume replays checkpoint.json "
    "and recomputes only missing cells, which is how the reference results "
    "survived several infrastructure interruptions without losing a single "
    "completed cell. --workers N forks N sampler-sharing workers; because "
    "cell seeds depend only on (method, density, rep), worker count has no "
    "effect on results \u2014 a property pinned by the determinism unit test. "
    "For a first end-to-end tour, run --quick, then inspect "
    "results/summary.csv: four methods at density 90 with two repetitions "
    "is enough to see every metric column populated and the coverage "
    "separation between SACRA-PF and its no-conformal ablation."))
story += callout_row([
    ("44", "unit tests (10 core + 16 select + 11 baselines + 5 data + 2 runner)"),
    ("< 3 s", "full test-suite wall time"),
    ("1,950", "cells in the full protocol"),
    ("4 + 3 + 6", "pilot + validation + test episodes per cell"),
])

# ══ 3. DATASET SCHEMA AND INGESTION ═══════════════════════════════════════
story += h1_block("3. Dataset Schema and Ingestion", para(
    "The ingestion contract is intentionally strict: a dataset either "
    "validates completely or the loader aborts with a rule identifier "
    "pointing at the first violated constraint. This design exists because "
    "the client's real dataset will replace the synthetic reference set, "
    "and silent schema drift is the classic failure mode of research "
    "pipelines. Validation rules V1\u2013V11 cover file presence, exact "
    "column sets, key uniqueness, referential integrity of task-to-DAG and "
    "edge-to-task references, acyclicity via Kahn's algorithm, and "
    "physically plausible ranges (non-negative sizes, positive rates, "
    "monotone mobility timestamps). The native format is CSV with a "
    "documented header; Parquet is supported as an optional documented "
    "extension, not a requirement."))
story += table_block(
    "Schema files and required columns",
    [["File", "Required columns", "Grain"],
     ["dags.csv", "dag_id, arrival_pool_s, n_tasks, seed", "one row per workflow"],
     ["tasks.csv", "task_id, dag_id, topo_idx, cycles, input_bits, is_critical",
      "one row per task"],
     ["edges.csv", "src_task_id, dst_task_id", "one row per dependency edge"],
     ["mobility.csv", "vehicle_id, slot, x_m, speed_mps",
      "vehicle position per slot"],
     ["meta.json", "schema_version, generator_seed, counts, notes",
      "dataset provenance"]],
    [0.18, 0.55, 0.27],
    "Table 3.1 - The five schema files. Exact column order is not "
    "significant; exact column names are (rule V2).")
story.append(para(
    "Ingestion converts the validated tables into domain objects without "
    "copying semantics: build_workflow reconstructs Workflow/Task objects "
    "with topology indices and depths, accepting both tuple and dict edge "
    "representations for forward compatibility. The EpisodeSampler then "
    "draws per-cell arrival streams: for a requested density it samples "
    "that many vehicles from the pool horizon, poisson-thins arrivals to "
    "the configured rate, and emits workflows in deterministic order "
    "derived from the cell seed. Because the sampler is seeded \u2014 not "
    "the dataset \u2014 the same dataset supports paired comparisons across "
    "all 13 methods, which is the statistical backbone of the evaluation "
    "protocol."))
story.append(code_block(
    "from sacra.data.schema import validate_dir\n"
    "from sacra.data.ingest import EpisodeSampler\n"
    "\n"
    "ds = validate_dir('data/reference')    # raises SchemaError(rule_id)\n"
    "sampler = EpisodeSampler(ds, cfg)\n"
    "episode = sampler.sample_episode(90, rng)   # list[Workflow]"))

# ══ 4. CORE SIMULATION MODULES ════════════════════════════════════════════
story += h1_block("4. Core Simulation Modules", para(
    "The core package is the paper's physical layer, and its modules are "
    "deliberately side-effect-free: primitives compute, schedulers "
    "mutate only their own pools, and the evaluator works on explicit "
    "copies until a commit. Understanding four entry points is sufficient "
    "to trace any decision. make_workflow builds a DAG with depths and "
    "critical-path estimates; enumerate_topologies produces the window-"
    "pruned candidate list for an arrival; CorePool.allocate performs the "
    "scan-then-insert scheduling; and evaluate_topology replays a chosen "
    "plan under realized channels with rollback tokens."))
story.append(heading("4.1 Scheduler contract", 1))
story.append(para(
    "CorePool.allocate(ready, dur) scans the pool's interval list for the "
    "earliest slot s<sub>0</sub> \u2265 ready where a free gap of length dur exists, "
    "inserts the interval at s<sub>0</sub>, and returns a token ((core, "
    "(s<sub>0</sub>, s<sub>0</sub>+dur))) usable for O(1) rollback. The scan-then-insert "
    "discipline is the invariant that prevents capacity violations: the "
    "allocator never trusts the caller's requested start time. A dedicated "
    "unit test interleaves out-of-order allocations on a single core and "
    "asserts the merged intervals remain disjoint \u2014 the exact regression "
    "class that once produced overlapping schedules during development."))
story.append(heading("4.2 Realized replay and rollback", 1))
story.append(para(
    "evaluate_topology(plan, realised=True, rng) re-simulates the chosen "
    "plan with Rayleigh-faded rates instead of nominal ones, re-checks "
    "every contact window of Equation (26), charges energy against the "
    "vehicle's battery with reserve enforcement, and returns the realized "
    "(delay, energy) pair or a failure reason. Rollback tokens accumulated "
    "during the replay are discarded on failure, restoring the episode "
    "state; on success they are committed and the corresponding Record is "
    "emitted to the calibration stream. This two-phase structure \u2014 "
    "simulate on copies, commit with tokens \u2014 is what allows Algorithm 1 "
    "to evaluate dozens of candidates per arrival without contaminating "
    "the live pools."))
story.append(code_block(
    "tok = pool.allocate(ready, dur)      # scan-then-insert, returns token\n"
    "s0 = tok[1][0]                       # actual inserted start\n"
    "pool.rollback(tok)                   # atomic undo\n"
    "\n"
    "res = evaluate_topology(wf, topo, state, realised=True, rng=rng)\n"
    "# res: (delay_s, energy_j) or None on window/battery failure"))

# ══ 5. SELECTION AND CALIBRATION STACK ════════════════════════════════════
story += h1_block("5. Selection and Calibration Stack", para(
    "The select package composes the four decision layers behind a single "
    "entry point, SACRAPolicy.decide(workflow, state, ctx), which returns "
    "a Decision object carrying the chosen Topology, the nominal delay and "
    "energy, the conformal bounds, the admission verdict, and the "
    "operating weight used. Decision objects double as the audit trail: "
    "every admitted workflow's full decision lineage (candidates, "
    "feasible set, Pareto front, winner, bounds) can be reconstructed "
    "from the episode logs, which is what makes the certification "
    "claim inspectable rather than anecdotal."))
story += table_block(
    "Selection stack entry points",
    [["Call", "Returns", "Notes"],
     ["non_dominated(cands)", "Pareto front list", "Eq. 44; deterministic ties"],
     ["tchebycheff_pick(front, w)", "winner index", "Eq. 45 augmented, rho=0.05"],
     ["ConformalModel.fit_scales(recs)", "scales (s_T, s_E)", "Eq. 48, floored MAD"],
     ["ConformalModel.fit_quantile(scores)", "q", "Eq. 53; inf guard (Eq. 54)"],
     ["ConformalModel.bounds(T_hat, E_hat)", "(T+, E+)", "Eq. 55"],
     ["ConformalModel.admit(T+, E+, D, ctx)", "bool", "Eq. 56 with n_min=50"],
     ["slow_update(observed_window)", "updated reservations", "Eq. 60 EMA in cycles/slow-window, clip to F_win"],
     ["gate_ok(m, demand_cycles)", "bool", "Eq. 39-40 gate: demand <= R_m + supp_frac*F_win"],
     ["provision(m, demand_cycles)", "lease cycles", "Eq. 39-40 supplementary lease accounting"]],
    [0.34, 0.24, 0.42],
    "Table 5.1 - The public surface of the selection stack. Every function "
    "is pure with respect to global state; the policy object owns "
    "mutable controller state.")
story.append(para(
    "The lifecycle orchestrator, run_lifecycle(cfg, net, episodes, ctx, "
    "seed, **flags), executes Algorithm 2 end-to-end and returns a "
    "LifecycleResult containing test records, test decisions, the frozen "
    "(w*, q) pair, pool sizes, and wall-clock timings. The four ablation "
    "flags (use_pareto, allow_handover, use_tt, use_conformal) each "
    "disable one layer while rerunning the full pilot-validation-test "
    "sequence with the same seed chain, so ablations are exact "
    "like-for-like comparisons rather than perturbations of a shared "
    "run. The flags are also the intended extension point for new "
    "ablations: add a flag, gate the corresponding stage in the policy, "
    "and register the variant in the experiment registry."))
story.append(code_block(
    "out = run_lifecycle(cfg, net, episodes, ctx, seed)      # full SACRA\n"
    "out = run_lifecycle(cfg, net, episodes, ctx, seed,\n"
    "                    use_conformal=False)                # ablation\n"
    "out.w_star, out.q_final, out.n_pilot, out.n_val         # frozen state"))

# ══ 6. BASELINES AND ABLATIONS ════════════════════════════════════════════
story += h1_block("6. Baselines and Ablations", para(
    "All eight baselines run inside one harness (sacra/baselines/common.py) "
    "that gives them identical eyes and hands as SACRA-PF: the same "
    "candidate enumeration, the same scheduler, the same window checks, "
    "the same replay evaluator, and the same reward definition "
    "r = hit \u2212 0.5\u00b7t/D \u2212 0.3\u00b7e/B. A baseline differs from the core "
    "method only in how it scores candidates (learned value versus "
    "conformal certification) and how it learns (disclosed budgets). "
    "Features are queue-naive analytic statistics in nine dimensions \u2014 "
    "pool occupancies, window slack, nominal delay and energy \u2014 so the "
    "learners see honest information, not hand-crafted advantages. The "
    "harness keeps its own EMA load estimate and its own replay buffer "
    "per method instance."))
story += table_block(
    "Baseline registry",
    [["Method", "Learner", "Disclosed adaptation budget"],
     ["DDPG-TTORA", "MLP actor-critic (hidden 16)", "online, per-episode updates"],
     ["Robust-TTS", "MLP + robust scaling", "online, per-episode updates"],
     ["REGAIL", "MLP with advantage estimate", "online, per-episode updates"],
     ["DOMDRL", "dual MLP critics", "online, per-episode updates"],
     ["CoTOP", "linear model on 9 features", "online, per-episode updates"],
     ["MORL-TBER", "linear, preference-conditioned", "online, per-episode updates"],
     ["EMOTO", "linear, multi-objective utility", "online, per-episode updates"],
     ["Dist-TD3", "MLP twin critics", "frozen after training episodes"]],
    [0.22, 0.40, 0.38],
    "Table 6.1 - The eight disclosed baseline adaptations. Learners are "
    "pure-NumPy two-layer MLPs or linear models; budgets mirror the "
    "simulator-adaptation disclosures in each baseline's source paper.")
story.append(para(
    "The ablation registry maps method names to flag dictionaries consumed "
    "by run_lifecycle: ABL-no-conformal sets use_conformal=False, "
    "ABL-no-pareto sets use_pareto=False, ABL-no-handover sets "
    "allow_handover=False, and ABL-no-two-timescale sets use_tt=False. "
    "Each ablation therefore reruns its own complete Algorithm 2 with "
    "identical seeds and traffic. ablation_summary() in "
    "sacra/ablations/ablations.py renders human-readable descriptions for "
    "reports, keeping documentation and code in one place. Adding a fifth "
    "ablation is a three-line change: one flag in the dictionary, one "
    "gate in the policy, one registry entry."))

# ══ 7. EXPERIMENT RUNNER AND OUTPUTS ══════════════════════════════════════
story += h1_block("7. Experiment Runner and Outputs", para(
    "run_suite(methods, densities, reps, cfg, ds_root, out_dir) is the "
    "protocol engine. It enumerates (method, density, rep) jobs, derives "
    "each cell's two seeds \u2014 the STREAM seed (GLOBAL_SEED + "
    "1000\u00b7density + 100000\u00b7rep, reduced mod "
    "2<super>3</super><super>1</super>) drives the episode sampler and the network instance so "
    "every method at a cell sees identical arrival streams and contact "
    "geometry, and the METHOD seed (stream seed + crc32(method) mod 977) "
    "drives only that method's policy, learner, and realised-replay "
    "generator \u2014 and executes cells on a fork-based worker pool that "
    "shares one validated sampler. Checkpointing is atomic "
    "(write-to-temp then os.replace), time-throttled to once per 20 "
    "seconds, and its keys are parsed with ast.literal_eval (never eval), "
    "so a tampered checkpoint file cannot execute code."))
story.append(para(
    "Outputs are versioned and self-describing. summary.json holds one "
    "aggregate row per (method, density) with means, 95% CIs, pooled "
    "Wilson coverage intervals, and the calibration extras (w*, q_final, "
    "n_pilot, n_val, calibrate_s); summary.csv is the same table in "
    "column-stable form for spreadsheets; raw/records_SACRA-PF_{d}.npy "
    "stores the eight-column record matrices (ctx, T-hat, E-hat, T, E, "
    "deadline, T-bound, E-bound) that power the headroom figures; and "
    "checkpoint.json enables byte-identical resumption. scripts/"
    "reaggregate.py rebuilds the summary purely from the checkpoint \u2014 "
    "useful when aggregation logic changes after a long suite, since no "
    "cell needs to be recomputed."))
story.append(code_block(
    "stream, m_seed = _cell_seeds(method, density, rep)\n"
    "# stream = (GLOBAL_SEED + 1000*density + 100000*rep) % 2**31\n"
    "# m_seed = (stream + zlib.crc32(method.encode()) % 977) % 2**31\n"
    "# stream drives sampler+network (paired across methods);\n"
    "# m_seed drives only this method's policy/learner/replay rng"))
story.append(para(
    "Cell metrics come from cell_metrics(records, n_arrivals, fails, "
    "decide_ms, calibrate_s): R_adm, R_succ, R_service, R_miss, "
    "mean_delay, mean_energy, coverage (k/n with Wilson CI), decide_ms, "
    "and calibrate_s. Service metrics are conditional on admission: a "
    "repetition that admits nothing emits NaN for R_service/R_miss and is "
    "excluded from the mean (the same convention as coverage). "
    "aggregate_reps then averages across the 30 "
    "repetitions with finite-population-aware CIs and pools coverage "
    "counts before computing Wilson intervals, which is the correct "
    "treatment when per-rep denominators differ; it also sums the "
    "per-cell replay-failure counts into the aggregated replay_fail "
    "column. Replay failures \u2014 admitted workflows whose realized "
    "execution could not complete \u2014 are charged to the admitting "
    "method's denominator for every method (SACRA-PF and ablations "
    "populate LifecycleResult.n_replay_fail from the test episodes; "
    "baselines accumulate their test-phase returns), never silently "
    "dropped."))

# ══ 8. TEST SUITE ═════════════════════════════════════════════════════════
story += h1_block("8. Test Suite", para(
    "Forty-four tests pin the implementation to the paper. They are "
    "arranged by layer and deliberately include adversarial cases that "
    "caught real defects during development: the scheduler capacity "
    "violation, the unweighted Tchebycheff max, the MLP call-signature "
    "error, and the relative-versus-absolute deadline comparison were all "
    "first caught by a failing test rather than by eyeballing results. "
    "The suite runs in under three seconds, fast enough to gate every "
    "commit, and it is fully deterministic \u2014 no test depends on wall "
    "time, machine word size, or dictionary ordering."))
story += table_block(
    "Test inventory",
    [["File", "Count", "Covers"],
     ["tests/test_core.py", "10",
      "window checks (Eq. 26a-d), scheduler disjointness, rollback, "
      "primitives, DAG depths"],
     ["tests/test_select.py", "16",
      "Pareto front, Tchebycheff weighting, MAD scales, quantile guards, "
      "bounds, window-unit coherence, slow-window cadence, Algorithm 2 "
      "end-to-end"],
     ["tests/test_baselines.py", "11",
      "harness fairness, reward function, learner updates, registry "
      "completeness, paired-stream seed protocol, replay-failure return"],
     ["tests/test_data.py", "5",
      "schema acceptance/rejection (V-rules), roundtrip, paired sampler "
      "determinism"]],
    [0.24, 0.10, 0.66],
    "Table 8.1 - Test inventory by layer. Every equation-bearing module "
    "has at least one property test and one adversarial test.")
story.append(para(
    "Two tests deserve highlighting for maintainers. "
    "test_algorithm2_lifecycle_end_to_end runs a full lifecycle at "
    "small scale and asserts finite calibration outputs plus "
    "non-degenerate coverage \u2014 it is the canary for the statistical "
    "stack and the test that most recently caught the deadline-units "
    "regression. test_paired_sampler_determinism samples the same "
    "(density, seed) twice and asserts identical arrival streams \u2014 it "
    "guards the pairing property that the whole evaluation protocol "
    "rests on. When touching any file under sacra/core or sacra/select, "
    "run the suite before and after; a green-to-green transition with "
    "changed behaviour almost always indicates a semantics change that "
    "the paper documentation must then absorb."))

# ══ 9. EXTENSION GUIDE ════════════════════════════════════════════════════
story += h1_block("9. Extension Guide", para(
    "The three most common extensions \u2014 plugging in the real dataset, "
    "adding a baseline, and adding a metric \u2014 are each designed as "
    "single-file changes. None requires touching the simulation core, "
    "and none invalidates existing results because every extension point "
    "is keyed by name and seed rather than by registry order. The "
    "sections below give the exact recipe for each."))
story.append(heading("9.1 Dropping in the real dataset", 1))
story.append(para(
    "Replace the five files in data/reference/ with identically-named, "
    "identically-columned exports from the client's pipeline and update "
    "meta.json's counts. validate_dir will either accept the directory "
    "(every downstream stage works unchanged) or abort with the first "
    "violated rule identifier, which is the intended debugging loop. Two "
    "practical notes: keep arrival_pool_s on the same wall-clock scale as "
    "the pool horizon (60 s) or adjust POOL_HORIZON_S in the generator "
    "config to match; and preserve the per-DAG seed column so that "
    "workflow-level stochasticity remains reproducible when vehicles are "
    "sampled differently at each density. No code change is expected or "
    "required \u2014 that is the contract."))
story.append(heading("9.2 Adding a baseline", 1))
story.append(para(
    "Implement a scorer class with reset(), observe(record), and "
    "score(features) -> float, register it in "
    "sacra/baselines/registry.py with a method name and learner budget "
    "line, and the harness handles the rest \u2014 candidates, scheduling, "
    "replay, reward, and metrics all come for free. The scored features "
    "are the nine analytic dimensions produced by candidate_features(); "
    "if a baseline needs more context, extend the feature builder rather "
    "than reaching into episode state from the scorer, so the fairness "
    "contract (same information for every method) remains verifiable by "
    "inspection. Finally add the name to ALL_METHODS so the suite "
    "picks it up, and run tests/test_baselines.py, which asserts every "
    "registered method can complete a two-episode smoke lifecycle."))
story.append(heading("9.3 Adding a metric", 1))
story.append(para(
    "Compute the per-cell value inside cell_metrics() (it sees every "
    "record and the arrival count), add the key to the aggregation list "
    "in aggregate_reps() if it should be averaged with a CI, and add the "
    "column name to the CSV writer's field list if it should appear in "
    "summary.csv. The split between per-cell computation and "
    "aggregation is deliberate: metrics that pool counts (coverage) "
    "belong in the aggregator's special handling, while rate metrics "
    "simply join the key list. Any new figure then reads summary.json "
    "directly, as the seven shipped scripts in make_figures.py "
    "demonstrate."))

# ══ 10. PERFORMANCE NOTES ═════════════════════════════════════════════════
story += h1_block("10. Performance Notes", para(
    "Profiled on a two-core worker, a SACRA-PF lifecycle cell costs about "
    "1.6 s: 93% inside Algorithm 1's decision path, dominated by "
    "evaluate_topology's per-candidate scheduling simulation, with "
    "Kahn topological sorting, candidate enumeration, and the Pareto "
    "sweep accounting for most of the remainder. Baseline cells are "
    "3\u201310\u00d7 cheaper because they reuse the harness's cached candidates "
    "and skip conformal bookkeeping. The full 1,950-cell protocol "
    "completes in roughly two hours at two cores, or about 25 minutes "
    "at eight workers on a desktop CPU; the checkpoint throttle keeps "
    "memory flat since the only growing artifact is the record dump, "
    "which is written once at suite end."))
story.append(para(
    "Three optimization levers exist if the protocol needs to scale "
    "further, in increasing order of effort. Worker count is free "
    "parallelism up to the core count because cells are independent and "
    "bit-reproducible. Candidate pruning could halve decision cost by "
    "capping enumerated topologies per arrival (the paper's own "
    "complexity note suggests keeping the two-cut limit); the current "
    "implementation prefers exhaustive enumeration for auditability. "
    "Vectorizing the per-core gap scan across cores in NumPy would "
    "accelerate the scheduler by roughly 2\u00d7 but would sacrifice the "
    "crystal-clear per-interval semantics that made the capacity bug "
    "catchable by a unit test \u2014 a trade this codebase deliberately "
    "declines at research scale."))
story.append(para(
    "Memory behaviour is bounded by design: episode state scales with "
    "pool length (24 slots) and vehicle count, the calibration stream is "
    "capped by the lifecycle's episode budget (about 500 records per "
    "cell), and checkpoint dumps store eight floats per record. The "
    "largest observed worker RSS during the full suite was under 300 MB "
    "per process at d = 150, leaving multi-worker execution comfortable "
    "on any modern laptop. For CI use, --quick plus the unit suite "
    "provides a sub-five-minute pipeline that exercises every module "
    "boundary without the full protocol's wall time."))
story.append(code_block(
    "# profile one cell\n"
    "python -m cProfile -s cumulative scripts/run_experiments.py --quick\n"
    "\n"
    "# fast gate for CI (unit suite + smoke suite)\n"
    "python -m pytest tests/ -q && python scripts/run_experiments.py --quick"))

doc = build_doc(
    OUT,
    "SACRA-PF Developer Documentation",
    "Repository guide, dataset schema, module API, experiment protocol, "
    "and extension recipes for the SACRA-PF research implementation",
    "SACRA-PF Research Implementation",
    story)
print("wrote", OUT)
