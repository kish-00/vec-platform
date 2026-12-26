# REAL-DATASET PROVENANCE (data/real)

Built by `scripts/build_real_dataset.py` (deterministic, seeds derived from
GLOBAL_SEED = 20260927). Two public sources; **no synthetic structure
anywhere**: DAG topology, per-task runtimes, per-task input/output sizes,
and vehicle trajectories all come from recorded executions.

## Sources

| Component | Source | License / citation |
|---|---|---|
| Workload (DAGs, tasks, edges) | **WfCommons WfInstances v1.5** — curated open-access production workflow executions (Pegasus, Nextflow, Makeflow systems) | CC-BY-4.0, Zenodo DOI `10.5281/zenodo.12510982` (R. F. da Silva et al., 2024); cite also WfCommons: Coleman et al., "The WorkflowHub" (IPDPSW 2022) |
| Mobility (vehicle speeds/positions) | **Porto Taxi Service Trajectory** — 442 taxis, GPS pings every 15 s, ~1.7 M trips (18 months, city of Porto) | UCI ML Repository id 339 (ECML/PKDD 2015 AGGC challenge); cite Moreira-Matias et al., "Predicting Taxi-Passenger Demand Using Streaming Data" (IEEE T-ITS 2013) |

## Eligibility and composition

- Instances with 10–60 tasks and a complete spec/execution join
  (every DAG task has a measured runtime): **25 instances** from 6 families
  — srasearch (10), nextflow (6), blast (5), montage (2), 1000genome (1),
  epigenomics (1).
- 2000 DAG records: instances cycled through a seeded permutation
  (coverage of every instance), each record an independent
  arrival/vehicle/deadline envelope draw.

## Conversion contract (also in meta.json `notes`)

- **C1 cycles** = `runtimeInSeconds × 2.0e9` (reference CPU mapping).
  Sub-millisecond tasks measured as exactly 0 s are floored to 1 ms
  (`2.0e6` cycles) — the model requires `cycles > 0` (validator V8).
- **C2 bits** = real file sizes × 8 (in = task input files,
  out = task output files).
- **C3 time-normalisation** — real DAG critical paths are typically minutes,
  far outside the paper's second-scale edge regime. Each instance is scaled
  by gamma = `target_cp_s / raw_cp_s` where `target_cp_s` is drawn from the
  REFERENCE dataset's empirical critical-path distribution
  (median 4.02 s, p90 5.45 s). Bits are scaled by the SAME gamma, so the
  measured compute:communication ratio of every task is preserved.
  Realised gamma: median 0.0044, range 0.0003–0.5052.
- **C4 arrivals** = per-vehicle Poisson(0.05/s) over the 60 s pool horizon,
  topped up uniformly to 2000 records (identical procedure to the synthetic
  reference generator; fresh seed SEED+13). 826 records fall within the
  24 s episode horizon used by the sampler.
- **C5 deadlines** = paper's slack rule
  (`deadline_from_slack`: D = slack × cp-estimate at 1.2 GHz, slack
  ~ U(0.9, 1.3)) applied to the NORMALISED real DAG.
- **C6 mobility.csv** = real trajectories: 15 s GPS pings of the first
  qualifying (MISSING_DATA = False, ≥ 8 pings) trajectory per taxi, 150
  taxis chosen by seeded shuffle; 1 s slot grid via linear interpolation;
  `x_m` = cumulative arclength along the real path (m); `speed_mps` =
  haversine segment speed interpolated to slot times, clipped to [0, 40] m/s.
  Empirical per-vehicle mean speeds: mean 10.17 m/s, range 2.5–22.5 m/s.
- **C7 runtime wiring** — the experiment network pairs vehicle v's speed
  with speed_pool[v] from this dataset (`Network.speed_pool`), keeping the
  paper's constant-speed ring abstraction with REAL speed statistics
  (direction randomised per the model).

## Determinism

All randomness derives from GLOBAL_SEED = 20260927 (+ fixed offsets);
re-running `scripts/build_real_dataset.py` reproduces these files
byte-for-byte (given the same source archives).

## Validation

`validate_dir(data/real)` passes V1–V11: 2000 DAG records, 72,960 task
rows, 130,240 edge rows, 3,750 mobility rows (150 vehicles × 25 slots).
