# Simulation data pipeline (Assumption 2)

The simulation produces **data only**. No plots, no fitted slopes, no aggregation.
Every downstream figure/table is reconstructed from the parquet afterward.

## Scope
Everything is **Assumption 2**: `P` is `(m,p)`-Doeblin with reference `psi(.) > 0`,
and `delta <= frak_p_and^2 / eps` with `eps > 2`, where
`frak_p_and := min{p_{s,a}(s') : p_{s,a}(s') > 0}`.

Assumption 1 is excluded: its kernels are `sqrt(delta/delta_max)`-uniform by
construction (`lambda = |S| sqrt(8 delta) = sqrt(f)` when `delta = f/(8|S|^2)`),
so it admits no instance with both a meaningful radius and real dynamics.

## Pipeline
```
config.py       declares the sweep (one control surface)
jobgrid.py      enumerates the grid; VERIFIES Doeblin per instance, drops failures
  -> driver.py     runs instances in parallel, resume-safe, one shard each
       -> simulate.py   run_job(spec) -> episode/timeseries/summary records (pure)
consolidate.py  shards -> star-schema parquet
sweep_kappa.py  condition-number checks (K1..K6) as data
```

## Two constraints enforced in jobgrid.py
1. **Doeblin threshold.** `psi(.)>0` needs every state reachable from every state
   in EXACTLY m steps under EVERY policy. For random supports this needs the
   intersection of the |A| action supports nonempty, roughly `b > |S|(|A|-1)/|A|`.
   Measured: `b_min-1` -> 0% Doeblin, `b_min` -> 50-92%, `b_min+1` -> 100%.
   Garnet branching is swept relative to `b_min = ceil(|S|(|A|-1)/|A|)`, and each
   instance's `(m_and, p_and)` is computed; non-Doeblin draws are dropped.
2. **Floor reachability.** The support floor cannot exceed `1/max|supp|`.
   `benchmark_envs.floor_support` mixes with uniform ON THE SUPPORT at weight
   `lam = floor*|supp|` (both terms are probability vectors on the same support,
   so no renormalisation and no slippage), and `_finalize` clamps `p_and` per
   instance and sets `delta = frak_p_and^2/eps`, giving `eps_eff == eps` exactly.

## Tables

### `instances.parquet` -- one row per (instance, eps)
`instance_id`, `family`, `eps`, `S`, `A`, `delta`, `param_*`, plus:
- `frak_p_and`, `p_and_used`, `eps_eff`  (Assumption 2 constants)
- `m_and`, `p_and_doeblin`, `doeblin_ok` (from the min-product DP)
- `p_rob = p_and*(sqrt(delta)(sqrt(eps)-sqrt(2)))^{m_and}`, `L_delta_and`
- `span_bound_m_over_prob = m_and/p_rob`  (Thm robust-m-span) vs `span_h_rob` (truth)
- `g_rob_star`, `g_nom_star`, `g_rob_of_pi_nom`, `pi_rob`, `pi_nom`
- `reversal`, `reversal_margin = g_rob_star - g_rob_of_pi_nom`
- `nu_min`, `nu_max` (worst-case stationary law, for the variance-aware bound)

### `runs.parquet` -- one row per job
`job_id`, `instance_id`, `algo` (`relaxed` = Alg. 2 | `nominal` = UCRL2),
`traj_seed`, `T`, `reg_pol_T`, `reg_rew_T`, `B_T`, `reward_T`, `K_T`, `gstar`,
`frac_time_optimal`.

### `timeseries.parquet` -- log-spaced checkpoints per job
`job_id`, `t`, `B_t`, `reg_pol_t`, `reg_rew_t`, `reward_t`, `gk_t`, `k_t`.

### `episodes.parquet` -- one row per episode per job, INCLUDING THE BOUND CHAIN
`job_id`, `k`, `t_start`, `tau`, `gk`, `span_hk`, `policy`, `g_rob_policy`,
`trigger_sa`, and (relaxed algo only) every bound the paper states on the SAME
object -- the operator gap `sigma^Q_{s,pi(s)}(h_k) - sigma^P_{s,pi(s)}(h_k)`:

| column | quantity | source |
|---|---|---|
| `row0_gap` / `sum_gap` / `max_gap` | the ACTUAL gap | truth |
| `row0_l1_kappa` / `sum_l1_kappa` | `||q-p||_1 * kappa_loc(q,h_k,delta)` | Lem. local-robust-backup-confidence-error |
| `row0_chi2_var` / `sum_chi2_var` | `lambda*_q sqrt(V_p(ell*_q) chi^2(q||p))` | Lem. chi-square-robust-backup-sensitivity |
| `row0_kappa_var` | `kappa_loc <= (sqrt(V_q(u)/delta)+2/3 span)/sqrt(eps delta)` | appendix |
| `row0_kappa_span` | `kappa_loc <= span(u)(1/(2 sqrt(delta))+2/3)/sqrt(eps delta)` | Prop. uniform-kappa-bound |
| `row0_unif_L` / `sum_unif_L` | `2 beta' * L_delta_and` | Cor. relaxed-lipschitz |
| `row0_kappa_loc`, `row0_lam_star`, `row0_l1`, `row0_chi2`, `row0_V_p_ell` | ingredients | |

### `shift.parquet` -- deployment-shift curves
`instance_id`, `policy_source` (`pi_rob_star` | `pi_nom_star` | `alg2_online` |
`ucrl2_online`), `delta_prime`, `worst_case_gain`.

### `kappa.parquet` -- instance-independent checks (K1, K3, K4, K6)

## Reproducibility
`run_config.json` (full CONFIG dump) and `skipped.json` (every dropped instance
with its reason) are written to `out_dir`. Job seeding is deterministic.
