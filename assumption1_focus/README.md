# robust_sim -- data-generating simulation suite for the AAAI robust average-reward paper

## Design: simulation outputs DATA; plotting happens after the fact
```
config.py         one control surface: every parameter of the whole sweep
jobgrid.py        enumerates the job grid (Cartesian product), enforces admissibility
driver.py         runs jobs in parallel, resume-safe, one shard per instance
  simulate.py     run_job(...) -> episode/timeseries/summary records (pure)
sweep_kappa.py    condition-number checks (K1..K6) as data
consolidate.py    shards -> star-schema parquet tables
analyze.py        DOWNSTREAM: builds figures from the parquet ONLY (never simulates)
```
The simulation never plots. Every figure is reconstructed from `data/*.parquet`,
so the same tables support any analysis you write later.

## Run the big sweep (RunPod)
```
python driver.py               # uses CONFIG.sweep.n_workers (0 => all cores)
python sweep_kappa.py          # condition-number data
python consolidate.py          # -> data/{instances,runs,timeseries,episodes,shift}.parquet
# then, after the fact:
python analyze.py              # -> data/figures/*.png
```
Resume-safe: each instance writes one shard `data/shards/<id>.pkl` and the driver
skips shards that already exist, so a preempted/killed run resumes for free. A big
run can take hours; that is expected and fine.

Smoke test first: `python driver.py --limit 5 --serial`.

## What gets swept (all configurable in config.py -> CONFIG.sweep)
- Families: riverswim, sixarms, garnet (random ensemble), plus the paper's
  assumption1 / relaxed / hard instances.
- Regimes: `assumption1` (rows smoothed to full support, floor sqrt(8 delta),
  runs robust + nominal online algorithms) and `relaxed` (known support, floor
  p_and, runs the Extensions algorithm).
- Size grids for garnet (S x A x instances), riverswim n, sixarms arms.
- Horizons, trajectory seeds, delta selection (auto-capped at 1/(8 S^2) under
  Assumption 1; delta = p_and^2/eps in the relaxed regime).

## Two correctness points baked into the pipeline
1. **Extensions algorithm = support-restricted robust EVI**, NOT enumeration over
   A^S policies. `robust_evi_supp` is proved equal to argmax_pi gbar_k^pi (verified
   against brute force on the hard instance across 39 confidence sets). So it runs
   in polynomial time at any |S|,|A| -- no policy cap, no quality loss.
2. **The hard instance (Thm 13) is a minimax family, one instance per horizon**
   with rho = rho(T) ∝ 1/sqrt(T), both signs. Running one fixed-rho instance at
   many horizons gives LINEAR regret (wrong); the sqrt(T) rate only appears across
   the rho(T) family. The rate is max over (sign, seed) at each T.

## Star schema (see DATA_SCHEMA.md)
instances / runs / timeseries / episodes / shift / kappa, all keyed by
instance_id / job_id for free joins.

## core.py is validated
`python test_core.py` -- 9 checks vs SLSQP / scipy linprog / finite differences,
all pass. This underlies every number the sweep produces.
