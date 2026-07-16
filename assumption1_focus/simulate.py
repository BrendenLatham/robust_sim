"""simulate.py -- the pure simulation core. run_job(spec) -> dict of record lists.

No plotting, no aggregation, no global state. Everything a downstream analysis
could want is emitted: episode records (complete description of the piecewise-
constant policy process), log-spaced trajectory checkpoints, and final summaries.
The instance's static quantities and the robustness-shift curves are computed by
separate functions so they run once per instance, not once per job.
"""
import numpy as np
import core as C
import benchmark_envs as B


# ---------------------------------------------------------------------------
def _log_checkpoints(T, n):
    """n geometrically-spaced integer checkpoints in [1, T] (dense early)."""
    if n >= T:
        return np.arange(1, T + 1)
    pts = np.unique(np.round(np.geomspace(1, T, n)).astype(int))
    return pts


def instance_static(env, delta, eps=None, regime="assumption1"):
    """Trajectory-independent quantities for one instance."""
    P, r, S, A = env["P"], env["r"], env["S"], env["A"]
    g_rob, h_rob, pi_rob = C.robust_vi_nominal(P, r, delta)
    g_nom, _, pi_nom = C.nominal_opt(P, r)
    g_rob_of_nom = C.robust_policy_eval(P, r, pi_nom, delta)[0]
    info = C.check_assumption(env, delta)
    rec = dict(
        S=int(S), A=int(A), delta=float(delta), regime=regime,
        eps=None if eps is None else float(eps),
        eta_P=float(P.min()), p_min=float(env.get("p_min", P[P > 0].min())),
        assumption1_holds=bool(info["holds"]),
        H_delta=float(info["H_delta"]),
        L_delta=float(C.L_delta_const(S, delta)),
        g_rob_star=float(g_rob), g_nom_star=float(g_nom),
        g_rob_of_pi_nom=float(g_rob_of_nom),
        span_h_rob=float(C._span(h_rob)),
        pi_rob=pi_rob.tolist(), pi_nom=pi_nom.tolist(),
        reversal=bool(not np.array_equal(pi_rob, pi_nom)),
        reversal_margin=float(g_rob - g_rob_of_nom),
    )
    return rec


def shift_curves(env, delta, deltas_prime, policies):
    """Worst-case gain g^pi_rob(delta') for each named policy over a delta' grid.
    `policies` is a dict name -> pi array. Returns list of row dicts."""
    P, r = env["P"], env["r"]
    rows = []
    for name, pi in policies.items():
        pi = np.asarray(pi)
        for dp in deltas_prime:
            if dp <= 0:
                g = C.nominal_gain(P, r, pi)[0]
            else:
                g = C.robust_policy_eval(P, r, pi, dp)[0]
            rows.append(dict(policy_source=name, delta_prime=float(dp),
                             worst_case_gain=float(g)))
    return rows


# ---------------------------------------------------------------------------
def run_job(env, delta, T, algo, traj_seed, gstar=None, n_checkpoints=200,
            eps=None, lo=None, algo_cfg=None):
    """Run one online rollout and emit episode + timeseries + summary records.

    algo in {"robust","nominal"}  -> Algorithm 1 / UCRL2 (run_online logic)
    algo == "relaxed"             -> Extensions algorithm over a policy set
    Returns dict(episodes=[...], timeseries=[...], summary={...},
                 pol_time={policy_tuple: steps}).
    """
    from config import CONFIG
    ac = algo_cfg or CONFIG.algo
    P, r, S, A = env["P"], env["r"], env["S"], env["A"]
    rng = np.random.default_rng(traj_seed)
    alpha = ac.alpha if ac.alpha is not None else 1.0 / T
    cps = set(int(x) for x in _log_checkpoints(T, n_checkpoints))
    cdf = np.cumsum(P, axis=2)
    det = (ac.reward_model == "deterministic")

    N = np.zeros((S, A)); Nsas = np.zeros((S, A, S))
    episodes, timeseries = [], []
    pol_time = {}
    s = ac.s0
    t = k = 0
    reward_sum = reg_pol = 0.0
    Bpre = Bmax = 0.0

    if algo == "relaxed":
        supp = P > 0
        if gstar is None:
            gstar = C.robust_vi_nominal(P, r, delta)[0]
    else:
        if gstar is None:
            gstar = C.robust_vi_nominal(P, r, delta)[0]
    grob_cache = {}

    def grob(pi):
        key = tuple(pi)
        if key not in grob_cache:
            grob_cache[key] = C.robust_policy_eval(P, r, np.array(key), delta)[0]
        return grob_cache[key]

    eta = np.sqrt(8 * delta)
    h = np.zeros(S)
    while t < T:
        k += 1
        Nk = N.copy()
        if algo == "relaxed":
            phat = np.where(Nk[:, :, None] > 0,
                            Nsas / np.maximum(Nk[:, :, None], 1.0), 0.0)
            for ss in range(S):
                for aa in range(A):
                    if Nk[ss, aa] == 0 or phat[ss, aa].sum() == 0:
                        phat[ss, aa] = supp[ss, aa] / supp[ss, aa].sum()
            beta = C.beta_prime(Nk, k, S, A, alpha)
            # Algorithm 2 policy selection == support-restricted robust EVI
            # (proved equal to argmax over all deterministic policies).
            gk, h, pi, _ = C.robust_evi_supp(phat, beta, r, delta, lo, supp,
                                             h0=h, tol=ac.evi_tol,
                                             max_iter=ac.evi_max_iter)
            span_hk = float(C._span(h))
            g_rob_pi = grob(pi)
        else:
            phat = np.where(Nk[:, :, None] > 0,
                            Nsas / np.maximum(Nk[:, :, None], 1.0), 1.0 / S)
            beta = C.beta_prime(Nk, k, S, A, alpha)
            if algo == "robust":
                gk, h, pi, _ = C.robust_evi(phat, beta, r, delta, eta, h0=h,
                                            tol=ac.evi_tol, max_iter=ac.evi_max_iter)
            else:
                gk, h, pi, _ = C.nominal_evi(phat, beta, r, h0=h,
                                             tol=ac.evi_tol, max_iter=ac.evi_max_iter)
            span_hk = float(C._span(h))
            g_rob_pi = grob(pi)

        gap = gstar - g_rob_pi
        t_start = t
        trigger = None
        while t < T and np.all(N < np.maximum(2.0, 2.0 * Nk)):
            a = int(pi[s])
            sn = int(np.searchsorted(cdf[s, a], rng.random()))
            R = r[s, a] if det else float(rng.random() < r[s, a])
            N[s, a] += 1; Nsas[s, a, sn] += 1
            reward_sum += R; reg_pol += gap
            Bpre += gk - R; Bmax = max(Bmax, Bpre)
            pol_time[tuple(pi)] = pol_time.get(tuple(pi), 0) + 1
            t += 1
            if t in cps:
                timeseries.append(dict(
                    t=int(t), B_t=float(Bmax), reg_pol_t=float(reg_pol),
                    reg_rew_t=float(gstar * t - reward_sum),
                    reward_t=float(reward_sum), gk_t=float(gk), k_t=int(k)))
            if N[s, a] >= max(2.0, 2.0 * Nk[s, a]):
                trigger = (int(s), int(a))
            s = sn
        episodes.append(dict(
            k=int(k), t_start=int(t_start), tau=int(t - t_start),
            gk=float(gk), span_hk=span_hk, policy=pi.tolist(),
            g_rob_policy=float(g_rob_pi), trigger_sa=trigger))

    summary = dict(
        reg_pol_T=float(reg_pol), reg_rew_T=float(gstar * T - reward_sum),
        B_T=float(Bmax), reward_T=float(reward_sum), K_T=int(k),
        gstar=float(gstar),
        frac_time_optimal=float(sum(v for pi, v in pol_time.items()
                                    if abs(grob(pi) - gstar) < 1e-9) / max(t, 1)))
    return dict(episodes=episodes, timeseries=timeseries, summary=summary,
                pol_time=[dict(policy=list(k), steps=int(v))
                          for k, v in pol_time.items()])
