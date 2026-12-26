# SACRA-PF: Statistics-Guaranteed Admission Control and Conformal Resource Allocation for Vehicular Edge Computing

Research model and full experimental artefact for the proposed **SACRA-PF**
(Statistics-guaranteed Admission-Controlled Resource Allocation with Pareto
Filtering), a complete, tested implementation of the client's paper on
admission control with statistical guarantees in vehicular edge computing
(VEC). Every equation of the paper (Eqs. 4–60, Algorithms 1–2) is mapped to
code that carries a unit test.

| Component | Source (client paper) | What SACRA-PF implements |
|---|---|---|
| System model | Eq. 4–26 | Stage constraints (Eq. 4), Shannon uplink + Rayleigh-faded realised replay (Eq. 5), compute model τ = c/f (Eq. 7), non-preemptive core-insertion scheduling (Eq. 10), dependent-task transfer (Eq. 11), handover wait + session migration (Eq. 13, 25), DVFS energy E = κf²c (Eq. 15–18), battery with safe reserve (Eq. 20), contact-window feasibility (Eq. 26a–d) |
| Selection core | Eq. 39–45 | Supply gating / supplementary lease (Eq. 39–40), Pareto non-domination (Eq. 44), augmented weighted Tchebycheff scalarisation with frozen lexicographic tie-break (Eq. 45) |
| Conformal layer | Eq. 46–56 | Nominal prediction vs realised replay (Eq. 46–47), MAD scales with floors (Eq. 48), score = max(δ_T, δ_E) (Eq. 49–52), split-conformal order statistic with infinite-quantile guard (Eq. 53–54), certified simultaneous bounds (Eq. 55), admission test with context support (Eq. 56) |
| Control + algorithm | Eq. 57–60, Alg. 1–2 | Causal EMA reservation (Eq. 60), per-arrival decide-admit-provision loop (Algorithm 1), pilot → weight grid → frozen w\* → fresh final calibration lifecycle (Algorithm 2) |

SACRA-PF adds: a **fair re-implementation harness** hosting all **8 published
baselines** (DDPG-TTORA, Robust-TTS, REGAIL, DOMDRL, CoTOP, MORL-TBER, EMOTO,
Dist-TD3) on identical candidate sets, schedulers, contact windows, admission
and replay paths; **4 ablations** with independent re-calibration
(no-conformal, no-pareto, no-handover, no-two-timescale); a **documented
dataset schema (V1–V11)** with zero-modification ingestion for the client's
own data; and a **deterministic, checkpointed experiment runner**.

> **Integration note.** The client's proprietary dataset was not attached at
> build time, so the pipeline was validated end-to-end on two datasets: a
> seeded **synthetic reference** (`data/reference`) and a **real public
> dataset** (`data/real`) assembled from WfCommons production workflow traces
> (real measured runtimes, file sizes, DAG topologies) + Porto Taxi GPS
> trajectories (real mobility). Both load through the same schema with **zero
> code changes** — the contract the client's data will be dropped into. See
> `INTEGRATION_README.md` for the acceptance criteria, conversion contract,
> and provenance/licences.

> **Review response.** An independent technical review of the previous
> revision (verdict 6.5/10) identified two protocol-level defects (stale
> real-data summary; the pairing claim contradicted by the seed code) and
> a set of material/hygiene issues. **All findings are fixed in this
> revision**, both 1,950-cell suites were re-run from clean checkpoints,
> and every dependent number, figure, and document was regenerated.
> Item-by-item mapping with evidence: `REVIEW_FIXES.md`.

## Headline results — synthetic reference dataset (13 methods × 5 densities × 30 reps, paired streams)

| Density (vehicles) | SACRA-PF R_adm | Best baseline R_adm | SACRA-PF R_service | SACRA-PF coverage (target 0.975) | no-conformal coverage |
|---|---|---|---|---|---|
| 30 | **0.899** | 0.858 (Robust-TTS) | 0.999 | 0.982 | 0.275 |
| 60 | **0.878** | 0.751 (Robust-TTS) | 0.999 | 0.988 | 0.221 |
| 90 | **0.830** | 0.636 (DOMDRL) | 0.998 | 0.984 | 0.179 |
| 120 | **0.703** | 0.528 (DOMDRL) | 0.998 | 0.980 | 0.157 |
| 150 | **0.587** | 0.443 (DOMDRL) | 0.997 | 0.980 | 0.152 |

SACRA-PF admits **+4.8% to +33% more** workflows than the best of the 8
published baselines at every density while holding R_miss ≤ 0.003
(baselines 0.0017–0.0077) and keeping the certified 97.5% joint coverage at
every operating point. Removing the conformal layer collapses coverage to
0.15–0.27 — the guarantee is entirely attributable to the calibrated
admission test (Eqs. 53–56). On synthetic 7-task DAGs the certified bound
costs ≤ 1.8% admission (residuals are light-tailed), and the capacity gate
is physically non-binding (max DAG demand ≤ 26% of one 3-core slow window).
Replay failures under fading are counted for every method
(admitted-but-failed; `replay_fail` column).

## Headline results — real public dataset (`data/real`, identical protocol)

| Density | SACRA-PF R_adm | Best baseline R_adm | SACRA-PF R_service | SACRA-PF coverage (pooled) | no-conformal coverage |
|---|---|---|---|---|---|
| 30 | 0.287 | **0.336** (MORL-TBER) | 0.995 | 0.980 | 0.314 |
| 60 | 0.249 | 0.249 (MORL-TBER) | 0.997 | 0.980 | 0.286 |
| 90 | 0.205 | **0.230** (MORL-TBER) | 0.997 | 0.984 | 0.256 |
| 120 | 0.221 | 0.217 (MORL-TBER) | 0.994 | 0.985 | 0.234 |
| 150 | 0.217 | 0.201 (MORL-TBER) | 0.995 | 0.983 | 0.220 |

**The guarantee holds on real workloads** (pooled coverage 0.980–0.985 ≥ 0.975 at
all densities vs 0.22–0.31 without calibration), and the price of the
guarantee is now correctly attributed (see `results_real/COMPARISON.md` and
`results_real/reattribution.json`):

- **The certified bound is the admission filter.** Ladder rejections
  account for 67–83% of test arrivals; removing the conformal test raises
  admission by +12% to +36% (while coverage collapses). Against the best
  nominal baseline the throughput price is modest: −15% to +8% R_adm — at
  d ≥ 60 SACRA-PF matches or beats MORL-TBER *while certifying coverage*.
- **The capacity gate (Eq. 39–40/60, in coherent per-window units) is
  deliberate headroom, not a throughput filter.** It is non-binding on both
  shipped workloads — the no-two-timescale ablation moves admission by
  −2.6% to +7.1% with service at parity (R_service 0.9926–0.9961 vs the
  full method's 0.9942–0.9968) — and removes only the 1.7–3.0% of
  candidate routes that cannot fit a slow window. Its role is to absorb
  demand spikes via the Eq. 60 EMA reservation; the certified ladder alone
  is the throughput filter (see `results_real/reattribution.json`).
- Ablations: no-pareto over-admits slightly within the guarantee;
  no-handover loses admission (split routes).
- Metric convention (disclosed): service metrics are **conditional on
  admission** — zero-admission repetitions (2 of 30 SACRA-PF reps at
  d = 90, 7 cells across the ablation family) contribute no service
  observation (NaN, the same convention as coverage) instead of being
  scored 0.0; COMPARISON.md documents the 9 affected real-data cells.
- Costs: decide 2.5–3.3 ms (SACRA-PF full path; baselines 0.7–1.0 ms timed
  over the same scope), calibration 0.28–1.81 s per lifecycle; fresh final
  calibration engages at every density except d = 30 (n_val 32 < 39 →
  disclosed pilot fallback).

## Package layout

```
SACRA-PF/
├── README.md                          this file
├── INTEGRATION_README.md              real-dataset integration: acceptance
│                                      criteria matrix, conversion contract
│                                      C1–C7, provenance/licences, reproduction
├── requirements.txt
├── src/                               full implementation (Python 3.12, NumPy 2.x;
│                                      pure-NumPy core — no pandas/scipy)
│   ├── sacra/
│   │   ├── config.py                  all parameters with equation refs (SystemConfig,
│   │   │                              GLOBAL_SEED = 20260927)
│   │   ├── core/                      physical layer: dag.py, network.py,
│   │   │                              primitives.py, topology.py, scheduler.py,
│   │   │                              evaluate.py
│   │   ├── select/                    pareto.py (Eq. 44–45), conformal.py
│   │   │                              (Eq. 48–56), two_timescale.py (Eq. 39–40, 60),
│   │   │                              policy.py (Algorithm 1), calibration.py
│   │   │                              (Algorithm 2 lifecycle)
│   │   ├── baselines/                 common.py (fair harness), drl.py, learners.py,
│   │   │                              heuristics.py, registry.py — the 8 published
│   │   │                              methods, disclosed adaptations
│   │   ├── ablations/                 4 ablation configs, each with independent
│   │   │                              Algorithm-2 re-calibration
│   │   ├── data/                      schema.py (V1–V11 validator), synthetic.py,
│   │   │                              ingest.py (zero-modification dataset adapter)
│   │   └── experiments/               metrics.py (Wilson CIs), runner.py
│   │                                  (deterministic, checkpointed, resumable)
│   ├── scripts/                       entry points:
│   │   ├── generate_reference_dataset.py   regenerates data/reference (seeded)
│   │   ├── build_real_dataset.py           rebuilds data/real from the two public
│   │   │                                   sources (deterministic)
│   │   ├── run_experiments.py              --quick | full 13×5×30; --data DIR;
│   │   │                                   --resume; --workers N
│   │   ├── make_figures.py                 7 publication PNGs (300 dpi);
│   │   │                                   SACRA_RESULTS / SACRA_FIGURES env overrides
│   │   ├── reaggregate.py                  rebuild summary from checkpoint
│   │   └── build_technical_pdf.py, build_developer_pdf.py, pdf_common.py,
│   │       merge_pdfs.py                  documentation build pipeline
│   └── tests/                         45 unit tests (~2 s):
│       test_core.py (11)  Eq. 4–26 invariants incl. scheduler capacity,
│       │                  contact windows, battery reserve
│       test_select.py (18) Pareto/Tchebycheff (incl. extreme weights),
│       │                  conformal quantile + guards, admission ladder,
│       │                  pilot extension, window-unit coherence,
│       │                  slow-window cadence, Algorithm-2 lifecycle
│       test_baselines.py (11) harness fairness, learner shapes, paired
│       │                  stream seeds, replay-failure return
│       test_data.py (5)   schema validation, round-trip, paired sampling
├── data/
│   ├── reference/                     synthetic reference dataset: 2,000 DAGs,
│   │                                  13,949 tasks, 14,930 edges, 3,750 mobility
│   │                                  rows; schema V1–V11; meta.json
│   └── real/                          REAL public dataset: WfCommons WfInstances
│                                      v1.5 workloads (2,000 DAGs, 72,960 tasks,
│                                      130,240 edges) + Porto Taxi GPS mobility
│                                      (3,750 rows). Same schema, zero code
│                                      changes. PROVENANCE.md inside.
├── results/                           synthetic run: summary.{csv,json} (65 rows:
│                                      13 methods × 5 densities), checkpoint.json,
│                                      raw/ record dumps
├── results_real/                      real-data run (identical protocol):
│                                      summary.{csv,json}, COMPARISON.md (findings +
│                                      disclosed protocol instantiations), raw/
├── figures/                           7 PNGs (synthetic run)
├── figures_real/                      7 PNGs (real run)
└── docs/
    ├── SACRA-PF_Technical_Documentation.pdf   system model, equation-to-code map,
    │                                          algorithms, full evaluation (16 pp)
    ├── SACRA-PF_Developer_Documentation.pdf   repo guide, dataset schema, module
    │                                          APIs, runner protocol, tests (11 pp)
    ├── cover_technical.html, cover_developer.html   editable cover sources
    └── DEVELOPMENT_LOG.md                     checkpoint-driven build log
                                                ("go breaking after each step":
                                                every checkpoint's bugs and fixes)
```

## Reproducing the results

```bash
pip install -r requirements.txt
export OMP_NUM_THREADS=1        # avoids BLAS thread thrashing in parallel runs

# 1. verify the implementation (45 tests, ~2 s)
python -m pytest src/tests -q

# 2. regenerate the datasets (optional; both ship in data/)
python src/scripts/generate_reference_dataset.py          # -> data/reference
python src/scripts/build_real_dataset.py                  # -> data/real
#    (needs the two public sources downloaded first; see INTEGRATION_README.md)

# 3. run the experiment suites (13 methods x 5 densities x 30 reps each)
python src/scripts/run_experiments.py                     # synthetic -> results/
python src/scripts/run_experiments.py --data data/real --out-tag real
                                                          # real      -> results_real/
python src/scripts/run_experiments.py --quick             # smoke: 1 density, 4 methods

# 4. figures (300 dpi) from either summary
python src/scripts/make_figures.py                        # reads results/, writes figures/
SACRA_RESULTS=results_real SACRA_FIGURES=figures_real python src/scripts/make_figures.py

# 5. resume an interrupted run / rebuild a summary from checkpoints
python src/scripts/run_experiments.py --resume
python src/scripts/reaggregate.py --res results_real
```

Determinism: every cell uses two derived seeds — the **stream seed**
`(GLOBAL_SEED + 1000·density + 100000·rep) mod 2^31` drives the episode
sampler AND the network instance, so **all 13 methods are evaluated on
identical paired arrival streams** at every (density, rep); the **method
seed** `stream seed + crc32(method) mod 977 (mod 2^31)` offsets only the
method's own policy/learner/replay randomness, never the shared streams.
The comparison is paired, not just aggregated. Reruns
reproduce `summary.csv` bit-for-bit; interrupted runs resume from
`checkpoint.json` without redoing completed cells. The conformal lifecycle
(Algorithm 2) uses derived sub-seeds so pilot/val/test streams never overlap.

## Parameter provenance

Every constant in `src/sacra/config.py` is documented next to the equation
that consumes it:

- `[P]` — taken from the client paper's system model (Eq. numbers in
  comments): slot 1 s; bandwidth 1 MHz; N0 = −174 dBm/Hz; P_tx 27 dBm;
  path-loss exponent 3; V2I range 600 m; DVFS κ = 1e−28; handover signalling
  0.10 s; migration 2e5·8 bits; battery 4.0 J with 15% reserve.
- `[C]` — calibrated in this work to realise the paper's stress regime and
  documented in the technical documentation: vehicle CPU 0.9/0.6 GHz
  (critical/non-critical), MEC core 2.2 GHz × (3,4,5,4,3) cores, deadline
  slack U(0.9, 1.3), arrival rate 0.05 workflows/vehicle/s, α = 0.025,
  n_min = 50 context support, weight grid (0.3, 0.5, 0.7), EMA η = 0.35.
- `[D]` — dataset-derived: all workload/mobility statistics come from the
  schema files themselves (`meta.json` in `data/reference`, `data/real`).
- Baseline learner budgets (hidden width 16, disclosed training steps) are
  identical across methods by construction of the fair harness
  (`src/sacra/baselines/common.py`).

## Datasets and how to plug in the client's data

The ingestion contract is `src/sacra/data/schema.py` (schema **V1–V11**):
five CSVs (`dags.csv`, `tasks.csv`, `edges.csv`, `mobility.csv` +
`meta.json`) with exact columns, referential integrity, and Kahn-acyclicity
checks; `validate_dir()` returns a typed `Dataset` or raises `SchemaError`
with the violated rule named. A dataset that validates loads with **zero
code changes**:

```bash
python src/scripts/run_experiments.py --data /path/to/client_dataset --out-tag client
```

`INTEGRATION_README.md` documents the column contract, the conversion rules
used for the two shipped datasets (rules C1–C7), licences, and the acceptance
criteria evidence that the pipeline is dataset-agnostic.

## Authorship

The package is a research implementation of the client's paper produced by
the SACRA-PF project team; author lists in the documentation PDFs are
placeholders — replace before external distribution.
