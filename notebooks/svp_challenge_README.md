# SVP Challenge

Notebook to apply our Gibbs sampler to a TU Darmstadt SVP challenge
instance. It reduces the basis, then iterates through a geometric
schedule of decreasing `sigma` values, running the `gibbs_svp` binary
for each. Each stage streams live events and stops when a short enough
vector is found, the best value plateaus, improvements stagnate, or
the user skips the stage manually.


## Prerequisites

- `gibbs_svp` binary built (see CMakeLists).
- Challenge file under `REPO/data/svp_challenge/svpchallengedim{DIM}seed{SEED_CHAL}.txt`.
- `fpylll` installed.


## Usage

1. Open `svp_challenge.ipynb`.
2. Edit Section **1. User settings** at the top:
   - `DIM`        — challenge dimension (40, 50, 60, ...).
   - `SEED_CHAL`  — which seeded instance to load.
   - `REDUCTION`  — `"LLL"` or `"BKZ"`.
   - `BKZ_BLOCK`  — blocksize for BKZ (ignored if LLL).
   - Sigma schedule, sampler config, and stopping rules — tweak as
     needed.
3. Run all cells top to bottom.
4. Live feedback while the run progresses:
   - Per-batch status line with stage, sigma, batch count, N, rate,
     stage-best, global-best.
   - Live plot redraws when the global best improves.
5. After the run, see Section 10 for the summary DataFrame and
   Section 11 for output file paths.


## Manual skip

- Driver cell prints the `SKIP` file path on startup.
- `touch <path>` in any terminal ends the current stage within ~0.5 s
  and moves on to the next sigma.


## Output layout

Each run gets its own folder named `dim{DIM}_seed{SEED_CHAL}_{red}`
where `{red}` is `lll` or `bkz{block}`. The layout is:

```
data/svp_runs/<run_tag>/
  basis_<run_tag>.txt            reduced basis passed to the binary
  stage00_sigma<val>_log.csv     per-stage progress log
  stage00_sigma<val>_best.csv    per-stage list of new-best vectors
  ...
  stages_<run_tag>.csv           one row per stage summary
  SKIP                           (ephemeral; present only while
                                  signalling a skip)

data/plots/svp/<run_tag>/
  svp_<run_tag>_dynamic_sigma.pdf    3-panel final plot
```

Multiple runs with different `DIM`, `SEED_CHAL`, or reduction never
overwrite each other.


## Sigma schedule

- `SIGMA_START` = smoothing-safe bound `ceil(max ||b*_i|| * eta_eps)`
- Geometric shrink with factor `SIGMA_FACTOR` (default 0.7) until
  `max(SIGMA_MIN_ABS, SIGMA_START * SIGMA_MIN_FRAC)` is reached.


## Per-stage stopping (priority order)

1. **bound reached** — `||v|| < bound`; whole run terminates.
2. **manual skip** — `SKIP` file; bypasses the warm-up.
3. **stagnation** — once at least `STAGNATION_WINDOW + 1` `new_best`
   events have been observed: time since the last one exceeds
   `STAGNATION_K * median(delta_t over last window)`.
4. **flat window** — last `N_WINDOW` improvements show cumulative
   relative change below `EPS_PLATEAU`.
5. **sample cap** — safety net at `STAGE_MAX_SAMPLES` samples.

Stopping rules 3 and 4 are only active after `STAGE_MIN_SEC` seconds.
While waiting for the first improvement of a stage, only rules 1, 2,
and 5 apply.


## Plot filtering

- A single `global_best_norm` is tracked across all stages.
- Only `new_best` events that improve this global value are plotted,
  so the overall curve is guaranteed monotone decreasing.
- Stages without global improvements (including skipped ones)
  contribute a horizontal segment at the previous global best; each
  stage gets a synthetic start/end point at the current global best
  so curves connect across boundaries.
- Stage colors use `tab10` (10 distinct hues, cycles after 10 stages).


## Notes

- Binary runs are invoked one per sigma stage; the C++ side keeps its
  chain state across batches within a stage, but precompute is redone
  at the start of each new stage (intentional, since sigma changes
  every stage).
- Each stage restarts at `x0 = 0` with `c = 0`.
- `--progress_every` is set to `BATCH * NUM_CHAINS` so the binary
  emits roughly one progress event per completed batch.
  