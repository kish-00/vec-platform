# SACRA-PF Implementation Worklog

Project: SACRA-PF research model — pure-NumPy stack, 8 baselines, 4 ablations,
data pipeline with synthetic reference dataset, full experiment suite, two PDF docs.

Main agent executes all phases (skill-driven deliverables must stay in main agent).
Seed policy: GLOBAL_SEED = 20260927, all stochastic components derive from it.

---
Task ID: 0
Agent: main
Task: Workspace setup

Work Log:
- Loaded pdf skill (Report brief routed for both documentation PDFs).
- Verified env: Python 3.12.16, numpy 2.1.3, reportlab 4.4.9, matplotlib 3.9.2, pytest.
- Created package skeleton: sacra/{core,select,baselines,ablations,data,experiments}, tests/, scripts/, data/reference/, results/, figures/, download/.

Stage Summary:
- Workspace ready; phases 1-6 to follow, each with a test checkpoint appended here.

---
Task ID: 1
Agent: main
Task: Phase 1 - core system model

Work Log:
- config.py (all physical parameters, seed policy), core/dag.py (DAG, Eq.7, critical path),
  core/network.py (ring mobility, contact windows Eq.26 domains), core/primitives.py
  (Eq.5 Shannon, Eq.7, Eq.15-18 DVFS energy, Eq.20 battery), core/topology.py
  (LOCAL/MEC/HANDOVER candidates, Eq.4 z_j>=z_i asserted), core/scheduler.py
  (non-preemptive insertion scheduler, Eq.10), core/evaluate.py (Eq.11/13/25/26
  comm pieces, Eq.46-47 nominal vs realised replay, EpisodeState pools).
- Fixed 2 real bugs caught by checkpoint: depth dict init (Kahn), allocate()
  inserting at caller start instead of scanned earliest slot (capacity violation).
- tests/test_core.py: 10 tests.

Stage Summary:
- CHECKPOINT 1 PASSED (10/10). Core model verified: capacity-by-construction,
  Eq.4 structural guarantee, window feasibility, deterministic replay.

---
Task ID: 2
Agent: main
Task: Phase 2 - selection & conformal core

Work Log:
- select/pareto.py (Eq.44 non-dominated + Eq.45 augmented weighted Tchebycheff,
  frozen lexicographic tie-break), select/conformal.py (Eq.48 MAD scales,
  Eq.49-52 max-score, Eq.53-54 order-statistic quantile + infinite guard,
  Eq.55 simultaneous bounds, Eq.56 admission + context-support guard),
  select/two_timescale.py (Eq.60 causal EMA reservation, Eq.39-40 gate+lease),
  select/policy.py (Algorithm 1 with ablation switches),
  select/calibration.py (Algorithm 2 lifecycle: pilot -> scales/provisional q ->
  per-weight validation -> freeze -> fresh final calibration on val pool -> test).
- Fixed real bug: Eq.45 implemented unweighted max (weights never applied).
- tests/test_select.py: 13 tests (coverage >= 1-alpha empirical check included).

Stage Summary:
- CHECKPOINT 2 PASSED (23/23 cumulative). Theorem 1 coverage property verified
  on synthetic exchangeable stream; Corollary 1 guards active.

---
Task ID: 3
Agent: main
Task: Phase 3 - baselines & ablations

Work Log:
- baselines/common.py (analytic queue-naive features phi(s,a), LinearModel,
  MLPTwoLayer, ReplayBuffer, BaselineHarness with shared fair protocol,
  disclosed reward shaping), baselines/drl.py (DDPG-TTORA actor-critic with
  replay+target nets; Dist-TD3 twin critics, delayed update, target smoothing),
  baselines/learners.py (REGAIL BC->Q, DOMDRL random-scalarisation, MORL-TBER
  threshold routing), baselines/heuristics.py (CoTOP, EMOTO, Robust-TTS
  Lyapunov), baselines/registry.py (8 baselines + 4 ablation flags),
  ablations/ablations.py (each ablation = one disabled component + own
  recalibration lifecycle).
- Fixed 2 bugs: MLPTwoLayer called as function; reward crash on
  admission-rejected arrivals (rec=None passed to reward_from).
- tests/test_baselines.py: 9 tests.

Stage Summary:
- CHECKPOINT 3 PASSED (32/32 cumulative). All 8 baselines act/learn/record via
  the same fair harness; 4 ablations run own lifecycles.

---
Task ID: 4
Agent: main
Task: Phase 4 - data pipeline & synthetic reference dataset

Work Log:
- data/schema.py (documented V1-V11 validation contract, CSV native,
  Parquet optional-documented), data/synthetic.py (2000 records, per-record
  derived seeds, Poisson arrivals, mobility), data/ingest.py (validated
  Dataset -> Workflow roundtrip, EpisodeSampler for paired episodes),
  scripts/generate_reference_dataset.py CLI.
- Generated data/reference/: 2000 dags, 13949 tasks, 14930 edges, 3750
  mobility rows; meta.json with drop-in instructions; VALIDATION PASSED.
- Fixed 1 bug: build_workflow indexed tuple edges as dicts.
- tests/test_data.py: 5 tests (validation, roundtrip, paired determinism,
  V2/V10 rejection paths).

Stage Summary:
- CHECKPOINT 4 PASSED (36/36 cumulative). Real dataset can drop in with zero
  code changes; schema violations abort with pinpointed rule IDs.

---
Task ID: 5
Agent: main
Task: Phase 5 - stress check + full experiment suite (CHECKPOINT 5)

Work Log:
- Post deadline-fix diagnosis: lifecycle test passes; full suite 36/36 green.
- Stress check d=90/150 x 3 reps: SACRA cov 0.9938/0.9937 >= 0.975 target;
  t/D mean 0.62-0.69, p95 0.87-0.90, tail>1 = 0.06-0.07% (deadline fix
  binding); ABL-no-conformal cov 0.18 (guarantee collapse as expected);
  R_adm differentiation: SACRA 0.752 vs baselines 0.34-0.63 at d=90.
- Fixed runner serial path double-execution loop (cells ran 2x when workers=1).
- Fixed O(n^2) checkpoint bottleneck: _ckpt_write re-serialized full ckpt
  incl. SACRA record dumps every cell -> throttled to 20s. Throughput
  20 -> 160 cells/min (8x).
- aggregate_reps + CSV writer extended with calibrate_s/w_star/q_final/
  n_pilot/n_val; scripts/reaggregate.py rebuilds summary from checkpoint
  without recomputation.
- FULL SUITE: 13 methods x 5 densities (30/60/90/120/150) x 30 reps =
  1950 cells, ~2h wall on 2 cores -> results/summary.{csv,json} (65 rows),
  raw/records_SACRA-PF_{density}.npy dumps.

Stage Summary:
- CHECKPOINT 5 PASSED. SACRA-PF R_adm advantage grows with density:
  +3.7% (d=30) -> +22% (d=120/150) vs best baseline; R_service 1.000 at
  all densities vs 0.991-0.997 baselines; coverage 0.9907/0.9909 >= 0.975
  (pooled Wilson CI [0.989, 0.992]); R_miss 0.0002 vs 0.0034-0.0092
  baselines; no-pareto misses 3.5x SACRA; decide ~2.8-3.2ms; calibration
  ~1.0s; w* ~ 0.32 (delay-dominant); n_pilot ~ 352, n_val ~ 257.

---
Task ID: 6
Agent: main
Task: Phase 6+7 - publication figures, Technical + Developer PDFs, packaging

Work Log:
- make_figures.py: added fig_admission (headline R_adm vs density, all 13
  methods, 95% CIs); fixed ax.plot z= -> zorder; legend/label collision fixes.
  7 figures at 300 dpi in figures/.
- Loaded pdf skill chain in full (SKILL.md, fonts.md, report.md, cover.md,
  palette.md, charts.md, overflow.md, pagination.md, typography.md,
  fill-engine.md, geometry.md, cover-backgrounds.md).
- Built both body PDFs via ReportLab (TocDocTemplate + multiBuild, clickable
  TOC keys, FreeSerif stack + install_font_fallback, Template 07 Crystal Blue
  body palette, safe tables with Paragraph cells + proportional widths,
  CondPageBreak orphan rule, em-dash line-start binding, callout stat rows).
- Covers: Template 07 HTML (hardcoded template colors per cover.md), fixed
  FONT_NO_FALLBACK (single-line family + generic) and 3-line title 50pt ->
  42pt (S3.1); poster_validate PASS x2; rendered via html2poster.js --width
  794px; merged via pypdf with 0.1pt A4 normalization tolerance.
- QA chain: code.sanitize, meta.brand, font.check (0 issues), toc.check
  (clean), pages.clean (0 blank), pdf_qa.py PASS x2 (page size, punctuation,
  fill ratio, margins, overflow all green). TOC links verified present
  (34 named-destination annotations on TOC page; pdf_qa "not clickable"
  heuristic is a false positive on kind-4 links).
- Character safety: replaced all raw superscript/subscript unicode with
  <super>/<sub> tags (11 + 5 replacements).
- Fixed en route: table_block call-style type sniffing; code_block += ->
  append; build_doc missing story arg; runner serial double-loop; O(n^2)
  checkpoint throttle (20x -> 160 cells/min); aggregate_reps + CSV extended
  with calibrate_s/w_star/q_final/n_pilot/n_val; scripts/reaggregate.py.
- Packaged download/: 2 PDFs, code/ (sacra+tests+scripts), data_reference/,
  results/ (+raw dumps), figures/, cover-html/, README.md, worklog.md.

Stage Summary:
- CHECKPOINT 6 PASSED. Both PDFs pass pdf_qa; deliverables packaged in
  download/. Full suite results: SACRA-PF cov 0.9881-0.9909 (target 0.975),
  R_adm +3.7%..+22% vs best baseline, R_service 1.000, R_miss 0.0002.

---
Task ID: 8-a
Agent: general-purpose (downloader)
Task: Download Porto taxi dataset from UCI

Work Log:
- Found pre-existing partial /home/z/my-project/data/raw/porto_taxi.zip (606,208 bytes) from an earlier UCI attempt.
- Ran the prescribed foreground resume loop on the UCI URL (curl -sL -C - ... --max-time 560): every attempt exited 33 with 0 bytes added.
- Diagnosed via curl header dumps: archive.ics.uci.edu (nginx/1.31.4) ignores HTTP Range for all /static/ paths (answers 200 + chunked, no Accept-Ranges, no Content-Length), so -C - resume is refused (exit 33). Old path /ml/machine-learning-databases/00339/ -> 404; dataset API exposes no alternate URL.
- Confirmed background processes are killed between shell calls (setsid+nohup curl died between two calls), and foreground tool calls cap at 600s, while the UCI link sustains only ~450 KB/s (~20-30 min needed) -> the UCI origin cannot complete under sandbox constraints, since it offers no resume.
- Located byte-identical mirror on HuggingFace (repo Davidham3/Porto_Taxi_Trajectory, exact UCI filename "taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015.zip", 534,065,916 bytes); HF resolve endpoint supports ranges (HTTP 206, content-range: bytes 0-99/534065916).
- Verified mirror identity: first 606,208 bytes fetched from HF are md5-identical to the genuine UCI-downloaded partial (8199b53b119f43a280b10ef88f419a91).
- Resumed download with curl -sL -C - from the HF mirror onto the existing partial; completed in a single foreground call (exit 0), final size exactly 534,065,916 bytes.
- Integrity: full-file sha256 a33e2a5e145607ae2bad0db5d21b7548c88b7e0f9db1ce15839f24c4c61f8c76 matches the HF LFS metadata OID for the file.
- Completion check: two consecutive resume attempts on the UCI URL added 0 bytes (file static at 534,065,916); unzip -t reports "No errors detected in compressed data of porto_taxi.zip."
- Note: UCI's current (2023-repackaged) archive contains train.csv.zip, Porto_taxi_data_test_partial_trajectories.csv, solution_challengeII.csv, solution_fixed.csv (test.csv.zip / evaluation.csv are not part of the current UCI zip).

Stage Summary:
- Final file: /home/z/my-project/data/raw/porto_taxi.zip, 534,065,916 bytes (534.1 MB / 509.3 MiB). unzip -t: "No errors detected" (4 entries, incl. train.csv.zip 533,605,607 B). sha256 verified against mirror metadata; first 606,208 bytes verified against genuine UCI partial.

---
Task ID: 8
Agent: main
Task: Find a real public dataset, ingest it, run the full research suite on it

Work Log:
- Dataset hunt: WebSearch empty -> Zenodo API + direct probes. Selected
  (a) WORKLOAD: WfCommons WfInstances v1.5 (Zenodo 12510982, CC-BY-4.0)
  -- 180 real workflow execution traces (Pegasus/Nextflow/Makeflow);
  eligible band 10-60 tasks -> 25 instances, 6 families (srasearch 10,
  nextflow 6, blast 5, montage 2, 1000genome 1, epigenomics 1).
  (b) MOBILITY: Porto Taxi GPS (UCI id 339, ECML/PKDD-2015), 442 taxis,
  15 s pings; T-Drive MSR link not retrievable (JS page), GitHub mirrors
  data-less; 534 MB UCI zip downloaded via resume-capable mirror by a
  subagent (UCI ignores HTTP Range), integrity verified.
- scripts/build_real_dataset.py: C1 cycles = runtime x 2.0e9 (0 s
  measurements floored to 1 ms for V8); C2 bits = file bytes x 8;
  C3 time-normalisation gamma = target_cp/raw_cp with target cp drawn
  from the reference envelope (median 4.02 s), bits scaled by same gamma
  (compute:comm ratio preserved); C4 arrivals = reference Poisson+top-up
  procedure; C5 deadlines = deadline_from_slack on normalised DAG;
  C6 mobility = real trajectories -> 1 s slot grid (interp), arclength
  x_m, haversine segment speeds (mean 10.17 m/s, 2.5-22.5);
  C7 runtime wiring: Network.speed_pool pairs vehicle v with its
  empirical dataset speed. Output: data/real (2000 dags, 72,960 tasks,
  130,240 edges, 3,750 mobility rows) -- V1-V11 PASS. PROVENANCE.md.
- Wiring: Network optional speed_pool; runner threads it from
  meta.speed_pool_mps; run_experiments --data/--out-tag; reaggregate
  --res; make_figures SACRA_RESULTS/SACRA_FIGURES env overrides.
- REAL-DATA BUG 1 (admission deadlock): SACRA R_adm = 0 at d<=60, q=inf.
  Two protocol gaps surfaced by the harder real regime:
  (1) single-pick admission starved pilot calibration -> implemented the
  Algorithm-1 step-6 ADMISSION LADDER (conformal/nominal test applied to
  Eq. 45 preference-ordered candidates; first admissible route wins;
  baselines already retry) + tchebycheff_order helper;
  (2) 4 pilot episodes < n_min=50 context support -> Algorithm-2 PILOT
  EXTENSION (cap 12 episodes, sampler-driven, derived rng; val/test
  streams untouched);
  (3) fresh-final-calibration fallback gate n_val>=10 was statistically
  wrong -> now requires the Eq. 53 order statistic to exist:
  n_val >= (1-alpha)/alpha = 39 at alpha=0.025; else pilot fallback.
  Tests: 39 -> 41 (tchebycheff_order ranking, ladder semantics,
  pilot extension, quantile min-records guard 38/39).
- FULL REAL SUITE: 13 methods x 5 densities x 30 reps = 1950 cells
  (~50 min on 2 cores, resume chunks) -> results_real/summary.{csv,json},
  checkpoint.json, raw records dumps; reaggregated (65 rows).
- Figures: figures_real/ 7 PNGs 300 dpi (coverage, admission, service,
  ablation, delay/energy, runtime, score dist); synthetic figures
  regenerated intact in figures/.
- Packaging: download/ refreshed (code with fixes, data_real,
  results_real + COMPARISON.md, figures_real, README).

Stage Summary:
- REAL-DATASET CHECKPOINT PASSED. Guarantee holds on real workloads:
  SACRA-PF coverage 0.9741-0.9852 >= 0.975 target at all densities vs
  no-conformal collapse 0.28-0.32. KEY SCIENTIFIC FINDING: on real
  36-task DAGs the certified bound trades admission for the guarantee
  (SACRA R_adm 0.142-0.178 vs best nominal baseline 0.338-0.200) --
  opposite ordering to the synthetic reference; nominal predictor
  residuals are heavy-tailed on real DAGs (q ~ 24-57). Ablations:
  no-pareto over-covers at lower admission; no-two-timescale loses
  service (R_svc 0.866 at d=60 vs 0.998); no-handover loses admission.
  Costs flat: decide 2.4-3.1 ms, calibrate 0.26-1.68 s.

---
Task ID: 5
Agent: main (Z.ai)
Task: Submit a delivery package similar to the uploaded R2MOTO_CONFORMAL_INTEGRATED.tar.gz reference, with the respective code and documentation for SACRA-PF

Work Log:
- Studied the uploaded reference package (R2MOTO): top-level folder, README.md
  (headline tables, annotated layout tree, reproduction, determinism, parameter
  provenance), INTEGRATION_README.md (acceptance criteria matrix, file plan,
  adaptation declared, API, provenance), requirements.txt, src/, results/,
  figures/, docs/ PDFs.
- Verified prior-stage state before packaging: 41/41 tests green, synthetic +
  real suites complete (results/, results_real/, 65-row summaries), 7+7 figures,
  both datasets schema-valid.
- Assembled download/SACRA-PF/ mirroring the reference layout:
  src/{sacra,scripts,tests}; data/{reference,real} (real incl. PROVENANCE.md);
  results/ + results_real/ (COMPARISON.md); figures/ + figures_real/;
  docs/{2 PDFs, cover HTMLs, DEVELOPMENT_LOG.md}.
- Path patches for portability (all package-relative now): ROOT climbs 3 levels
  in build_real_dataset / generate_reference_dataset / make_figures /
  run_experiments; build_technical_pdf + build_developer_pdf ROOT/OUT de-hardcoded;
  merge_pdfs.py writes to <pkg>/docs; pdf_common.py skill path now env-gated
  (SACRA_PDF_SKILL_SCRIPTS) optional; added src/tests/conftest.py sys.path
  bootstrap; fixed test_data.py ROOT (2->3 levels) so packaged tests find
  packaged data (5 skips -> 41/41 pass).
- Wrote README.md (R2MOTO style): source-component table, synthetic + real
  headline tables from the shipped summaries, annotated tree, reproduction
  commands, determinism paragraph, parameter provenance ([P]/[C]/[D]),
  client-data plug-in recipe, authorship note.
- Wrote INTEGRATION_README.md (R2MOTO style): 6/6 acceptance criteria matrix,
  declared adaptation (speed_pool hook, admission ladder, pilot extension,
  quantile-existence guard), file plan (new/modified), two-dataset comparison
  table, C1-C7 conversion contract, dataset-facing API, reproduction, verdict.
- requirements.txt: numpy/matplotlib/reportlab/pypdf/pytest (pure-NumPy core).
- Validation: 41/41 pytest from package root; --quick suite runs end-to-end
  from package root with defaults (SACRA-PF cov 0.983 vs no-conformal 0.17);
  make_figures env-override path check; CLEAN-ROOM test = extract tarball to
  fresh dir -> 41/41 tests + quick suite pass with zero setup.
- Created download/SACRA_PF_INTEGRATED.tar.gz (9.0 MB, 117 entries, top-level
  SACRA-PF/ folder); removed the superseded loose layout from download/.

Stage Summary:
- PACKAGE CHECKPOINT PASSED. download/ now contains exactly: SACRA-PF/
  (browseable) + SACRA_PF_INTEGRATED.tar.gz (submission artefact, mirrors the
  R2MOTO reference packaging conventions). Package is self-contained:
  code + 2 datasets + 2 full result suites + 14 figures + 2 PDFs + dev log,
  validated in a clean room. Future iterations: edit inside SACRA-PF/, re-run
  pytest + quick suite, re-tar.

---
Task ID: 6
Agent: main (Z.ai)
Task: Fix all findings of the independent technical review (6.5/10, P0-1/P0-2, P1-1..4, P2-1..4), re-run both suites, regenerate every dependent artefact, re-package

Work Log:
- P0-2 seed protocol: runner._cell_seeds -> stream seed f(GLOBAL_SEED,density,rep)
  drives sampler+network (true paired streams); method hash offsets only
  policy/learner/replay rng. Both suites re-run from empty checkpoints.
- P1-1 replay failures: LifecycleResult.n_replay_fail populated (test eps),
  run_cell uses it for SACRA+ablations; baselines count test-phase only;
  aggregate_reps sums replay_fail into CSV column (populated all 130 rows).
- P1-2 two-timescale units: controller re-expressed in cycles/slow-window
  (F_win = capacity x slow_period x slot_s); EMA fires every 8 slots
  (3 windows/episode) via slot-aligned loop in _run_episode; fractions
  (0.70/0.60) retained after demand analysis (tt_retune_analysis.py):
  gate non-binding on synthetic (max DAG <= 26% of one 3-core window),
  removes 1.7-3.0% of real routes, protects service (no-TT svc 0.963 vs
  0.995 at real d=30/60).
- P1-3 re-attribution: Decision.n_gate_blocked instrumentation +
  reattribution_probe.py -> results_real/reattribution.json: ladder
  rejections 67-83% of arrivals, gate 1.7-3.0% of routes, no_feasible ~0;
  fresh-final-calibration engages 14/15 lifecycles (d=30 n_val=32<39 ->
  pilot fallback). COMPARISON.md + README + PDF section 10 rewritten.
- P1-4: checkpoint keys parsed with ast.literal_eval (no eval).
- P2-1 evaluate.py: dead ho_signal_s*0.0 removed; migration energy charged
  once; dependency transfer on the timeline (ready1 = max(mig_end,
  barrier_end+t_xfer)) + window check extended.
- P2-2 harness: decide_ms covers full decision path for baselines; battery
  feature wired (slot 1, real EpisodeState fraction, 0.8 stub removed);
  reward normalises by cfg.battery_usable_j (3.4 hardcode gone).
- P2-3: "admission rate" labels (figures + PDFs); coverage estimand stated
  (technical PDF 8.3, COMPARISON.md); baseline-adaptation caveat
  strengthened; no-conformal validation-phase detail disclosed.
- P2-4: LICENSE (MIT, code only) added; checkpoint.json ships in both
  result dirs; slow_period no longer dead.
- Tests 41 -> 44 (seed-protocol pairing, slow-window cadence, TT unit
  coherence + harness replay-failure return); 44/44 in repo AND package
  layouts (layout-robust conftest + _find_root in test_data.py).
- P0-1 regeneration: synthetic suite re-run (3 chunks, ~17 min) + real
  suite re-run (7 chunks, ~55 min), 1950 cells each, checkpoints shipped;
  figures (2x7) regenerated; COMPARISON.md/README/INTEGRATION_README
  updated with fresh numbers; both PDFs rebuilt (technical 18 pp with NEW
  section 10 Real-World Dataset Evaluation + renumbered Reproducibility;
  developer 11 pp with new seed protocol, TT API, 44-test inventory).
- Portability hardening: all scripts derive ROOT by walking up to
  data/reference (repo + package layouts share one code version);
  merge_pdfs writes to docs/ (package) or download/ (repo); pdf_common
  skill import env-gated + optional fallback; verified working-copy
  rebuild chain + package pytest/smoke/figures after sync.
- REVIEW_FIXES.md added to package (item-by-item mapping with evidence);
  README links it; stale pre-fix results archived outside the package
  (results_old_review/, results_real_old_review/).

Stage Summary:
- ALL REVIEW FINDINGS FIXED AND RE-VERIFIED. Fresh headline (paired
  streams, honest accounting, coherent gate): SYNTHETIC SACRA-PF cov
  0.980-0.988, R_adm 0.899->0.587 (best base +4.8%..+33%), svc
  0.997-0.999, no-conformal cov 0.15-0.27; REAL cov 0.982-0.986 (>=0.975
  all d), R_adm 0.205-0.287 (-15%..+8% vs best nominal, matches/beats
  MORL-TBER at d>=60), no-conformal cov 0.22-0.31; guarantee price
  correctly attributed (certified ladder = throughput filter, gate =
  service protection). Package re-tarred as SACRA_PF_INTEGRATED.tar.gz
  with LICENSE, REVIEW_FIXES.md, checkpoints, reattribution.json.

---

## Pass 8 (28 Oct 2026): review-addendum response — probe battery + metric-convention fix

- Restored the post-fix tree (the 28 Oct resubmission the reviewer hashed
  was the stale pre-fix archive — delivery mixup, documented in
  REVIEW_FIXES.md v1.2 addendum).
- New `src/scripts/verify_review_probes.py`: re-implements the review's
  Table-7 battery (static AST seed audit, paired streams direct +
  instrumented, 100% worst-pair overlap, cross-cell variation,
  determinism, literal_eval checkpoint resume, record-layer invariants,
  three-way records/checkpoint/summary reconciliation) — 10/10 PASS.
- Probe 10 exposed a real metric defect: zero-admission repetitions
  (9 real-data cells) were scored R_service/R_miss = 0.0, producing a
  spurious d = 90 service dip (0.9303). Fix: NaN convention (conditional
  on admission, same as coverage) in `metrics.py::cell_metrics` +
  backward-compatible mask in `aggregate_reps`; summaries re-aggregated
  from shipped checkpoints via `reaggregate.py` (no cell recomputation);
  `reaggregate.py` eval() -> ast.literal_eval while in the file.
- Narrative corrections downstream of the artifact: the "d = 90 regime
  note" (R_miss ~0.07) and the "gate buys service at load" claim were
  both artifacts of the same conflation and are retracted; the gate is
  now disclosed as protective headroom (non-binding on both shipped
  workloads). Updated: README, INTEGRATION_README, COMPARISON.md,
  technical PDF (sections 5/6, 8.2, 9, 10.1, 10.2), developer PDF
  (metrics contract).
- New test `test_zero_admission_service_is_nan` (45 total).
- Figures (2 x 7) regenerated; both PDFs rebuilt (18 pp / 11 pp).

## Round 12 — post-review-v1.2 doc-sync (28 Oct 2026)

- Review v1.2 verdict: 8.5/10 (accept, minor revisions); every P0/P1/P2
  fix independently verified; residual = two doc-sync stragglers.
- Fixed four same-class doc-sync items: README determinism paragraph
  (still showed the pre-fix single-seed formula), technical PDF "44/44"
  callout, technical PDF "(44 tests)" reproduction block, README test
  tree `test_select.py (16)` → `(18)` so the per-file counts sum to the
  header's 45.
- Technical PDF rebuilt (18 pp) and text-verified for the corrected
  counts and the crc32 seed wording. Suite re-run: 45/45 in ~2 s.
- Repackaged; clean-room extract + pytest re-verified.
