# Simulation data pipeline

Philosophy: **the simulation produces data, nothing else.** No plots, no fitted
slopes, no aggregation baked in. Every downstream figure is reconstructed from
the parquet tables afterward. If a plot needs a number, that number is in the
data.

## Pipeline
```
config.py            declares the full sweep (env families, sizes, seeds, horizons)
  -> driver.py       enumerates the job grid, runs jobs in parallel, writes shards
       -> simulate.py   run_job(spec) -> record dicts   (pure, no I/O side effects
                        beyond its own shard; no plotting)
  -> sweep_kappa.py  the condition-number sweeps (instance-independent), -> shard
  -> consolidate.py  merges shards into the star-schema parquet tables below
  -> (later, separate) any plotting script reads the parquet
```
Every job is independent and idempotent: its output shard is named by a
deterministic `job_id` hash, and the driver skips jobs whose shard already
exists. A crashed/ös killed worker costs exactly the jobs in flight, and a
re-run resumes. This is what makes it safe on a preemptible RunPod box.

## Star schema (one directory of parquet datasets under CONFIG.sweep.out_dir)

All tables share `job_id` / `instance_id` keys so downstream code can join freely.

### `instances.parquet` — one row per (env instance, delta)
Static, trajectory-independent quantities computed once per instance:
- `instance_id` (hash of family+params+instance_seed+delta)
- `family` (riverswim|sixarms|garnet|assumption1|relaxed|hard), `S`, `A`
- `regime` (assumption1|relaxed), `delta`, `eps`, `instance_seed`, params...
- `eta_P`, `p_min`, `assumption1_holds`, `minorize_ub`
- `g_rob_star`, `g_nom_star`, `span_h_rob`, `H_delta`, `L_delta`
- `pi_rob` , `pi_nom` (json), `reversal` (bool), `reversal_margin`
  (= g_rob_star - g_rob(pi_nom): robust suboptimality of the nominal-opt policy)

### `runs.parquet` — one row per job (instance × algo × traj_seed × horizon)
Final-horizon summaries:
- `job_id`, `instance_id`, `algo` (robust|nominal|relaxed), `traj_seed`, `T`
- `reg_pol_T` (robust policy regret at T), `reg_rew_T` (reward regret at T)
- `B_T` (optimistic regret B(T)), `reward_T`, `K_T` (episodes)
- `frac_time_optimal` (fraction of steps the deployed policy was g-optimal)

### `timeseries.parquet` — many rows per job (log-spaced checkpoints)
Everything needed to fit rates / draw learning curves:
- `job_id`, `t`, `B_t`, `reg_pol_t`, `reg_rew_t`, `reward_t`, `gk_t`, `k_t`
Checkpoints are geometrically spaced (dense early, sparse late) so log-log fits
are clean and storage is O(log T) per job, not O(T).

### `episodes.parquet` — one row per episode per job
The policy process is piecewise constant on episodes, so this is complete
information about what the learner did:
- `job_id`, `k`, `t_start`, `tau` (length), `gk`, `span_hk`, `policy` (json),
  `g_rob_policy` (true robust gain of that episode's policy), `trigger_sa` (json)

### `shift.parquet` — robustness-payoff curves (many rows per (instance, policy))
Deploy a policy, evaluate its exact worst-case gain over a grid of deployment
radii delta'. One row per (instance, policy_source, delta'):
- `instance_id`, `policy_source` (pi_rob_star|pi_nom_star|alg1_online|ucrl2_online)
- `delta_prime`, `worst_case_gain`
`alg1_online` / `ucrl2_online` are the tau-weighted mixtures the online runs
actually deployed (averaged over traj seeds).

### `kappa.parquet` — condition-number sweeps (instance-independent)
The exact appendix checks, as data (K1..K6 from the old exp_kappa):
- `check` (K1..K6), `delta`, `eta`/`p`/`eps`/`T` as applicable,
  `kappa`, `lambda`, `x_eta`, `pred`, `bound`, `holds`

## Reproducibility
- Every run writes `run_config.json` (a full dump of CONFIG) and `git_note.txt`
  (or a config hash) into out_dir.
- Job seeding is deterministic: rng = default_rng(hash(instance_seed, traj_seed)).
- Nothing is random that isn't seeded from the job spec.
