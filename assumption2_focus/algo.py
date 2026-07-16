import numpy as np
import core as C


def run_online(env, delta, T, alpha=None, seed=0, robust=True, s0=None,
               track_regret=True, gstar=None, algo_cfg=None):
    """
    Algorithm 1 (robust=True) or UCRL2 (robust=False).
    Returns dict with cumulative reward, robust policy regret, episode data.
    All rollout knobs (reward model, logging interval, alpha, s0, EVI tol) come
    from `algo_cfg` (defaults to CONFIG.algo) unless passed explicitly.
    """
    from config import CONFIG
    ac = algo_cfg or CONFIG.algo
    P, r, S, A = env["P"], env["r"], env["S"], env["A"]
    eta = np.sqrt(8 * delta)
    alpha = (ac.alpha if ac.alpha is not None else 1.0 / T) if alpha is None else alpha
    s0 = ac.s0 if s0 is None else s0
    rec_every = ac.record_every
    det_reward = (ac.reward_model == "deterministic")
    rng = np.random.default_rng(seed)

    N = np.zeros((S, A))
    Nsas = np.zeros((S, A, S))
    Nk = np.zeros((S, A))          # counts frozen at episode start

    if gstar is None and track_regret:
        gstar, _, _ = C.robust_vi_nominal(P, r, delta)

    pol_cache = {}

    def grob(pi):
        key = tuple(pi)
        if key not in pol_cache:
            pol_cache[key] = C.robust_policy_eval(P, r, np.array(key), delta)[0]
        return pol_cache[key]

    cdf = np.cumsum(P, axis=2)

    s = s0
    t = 0
    k = 0
    h = np.zeros(S)
    reward_sum = 0.0
    reg_pol = 0.0
    Bpre = 0.0          # running  sum_{k,t} (g_k - R_t)
    Bmax = 0.0          # B(T) = max over prefixes
    pol_time = {}
    rec = dict(t=[], reg_pol=[], reg_rew=[], B=[], gk=[])
    while t < T:
        k += 1
        Nk = N.copy()
        phat = np.where(Nk[:, :, None] > 0,
                        Nsas / np.maximum(Nk[:, :, None], 1.0),
                        1.0 / S)
        beta = C.beta_prime(Nk, k, S, A, alpha)
        if robust:
            gk, h, pi, _ = C.robust_evi(phat, beta, r, delta, eta, h0=h,
                                        tol=ac.evi_tol, max_iter=ac.evi_max_iter)
        else:
            gk, h, pi, _ = C.nominal_evi(phat, beta, r, h0=h,
                                         tol=ac.evi_tol, max_iter=ac.evi_max_iter)
        gap = (gstar - grob(pi)) if track_regret else 0.0

        while t < T and np.all(N < np.maximum(2.0, 2.0 * Nk)):
            a = int(pi[s])
            sn = int(np.searchsorted(cdf[s, a], rng.random()))
            R = r[s, a] if det_reward else float(rng.random() < r[s, a])
            N[s, a] += 1
            Nsas[s, a, sn] += 1
            reward_sum += R
            reg_pol += gap
            Bpre += gk - R
            Bmax = max(Bmax, Bpre)
            pol_time[tuple(pi)] = pol_time.get(tuple(pi), 0) + 1
            t += 1
            if t % rec_every == 0:
                rec["t"].append(t)
                rec["reg_pol"].append(reg_pol)
                rec["reg_rew"].append(gstar * t - reward_sum)
                rec["B"].append(Bmax)
                rec["gk"].append(gk)
            s = sn
    return dict(K=k, reward=reward_sum, reg_pol=reg_pol, gstar=gstar, B=Bmax,
                rec={kk: np.array(v) for kk, v in rec.items()},
                pol_time=pol_time, pol_cache=pol_cache)


# ------------------------------------------------------------------ envs
def sample_env(rng, S, A, eta):
    """Rows uniform on {q in Delta : q >= eta}."""
    lo = eta
    P = np.empty((S, A, S))
    for s in range(S):
        for a in range(A):
            w = rng.dirichlet(np.ones(S))
            P[s, a] = lo + (1 - S * lo) * w
    r = rng.uniform(0, 1, (S, A))
    return C.make_env(P, r)


def find_reversal_env(delta, S=3, A=2, eta=0.22, n_try=4000, seed=1):
    """Find an instance where the nominal-optimal and robust-optimal policies differ."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_try):
        env = sample_env(rng, S, A, eta)
        _, _, pi_nom = C.nominal_opt(env["P"], env["r"])
        _, _, pi_rob = C.robust_vi_nominal(env["P"], env["r"], delta)
        if np.array_equal(pi_nom, pi_rob):
            continue
        g_rob_of_rob = C.robust_policy_eval(env["P"], env["r"], pi_rob, delta)[0]
        g_rob_of_nom = C.robust_policy_eval(env["P"], env["r"], pi_nom, delta)[0]
        gain = g_rob_of_rob - g_rob_of_nom
        if best is None or gain > best[0]:
            best = (gain, env, pi_nom, pi_rob)
    return best


def run_online_relaxed(env, delta, T, lo, policies, seed=0, s0=None, algo_cfg=None):
    """Extensions algorithm: pi_k = argmax_pi gbar_k^pi over a finite policy set."""
    from config import CONFIG
    ac = algo_cfg or CONFIG.algo
    P, r, S, A = env["P"], env["r"], env["S"], env["A"]
    supp = P > 0
    alpha = ac.alpha if ac.alpha is not None else 1.0 / T
    s0 = ac.s0 if s0 is None else s0
    rng = np.random.default_rng(seed)
    N = np.zeros((S, A)); Nsas = np.zeros((S, A, S))
    grobs = [C.robust_policy_eval(P, r, pi, delta)[0] for pi in policies]
    gstar = max(grobs)
    cdf = np.cumsum(P, axis=2)
    s, t, k, reg = s0, 0, 0, 0.0
    hs = [np.zeros(S) for _ in policies]
    wrong_time = 0
    while t < T:
        k += 1
        Nk = N.copy()
        phat = np.where(Nk[:, :, None] > 0, Nsas / np.maximum(Nk[:, :, None], 1.0), 0.0)
        # unvisited (s,a): fall back to uniform on the known support
        for ss in range(S):
            for aa in range(A):
                if Nk[ss, aa] == 0 or phat[ss, aa].sum() == 0:
                    phat[ss, aa] = supp[ss, aa] / supp[ss, aa].sum()
        beta = C.beta_prime(Nk, k, S, A, alpha)
        gk = []
        for i, pi in enumerate(policies):
            g, hs[i] = C.robust_policy_evi(phat, beta, r, pi, delta, lo, supp,
                                           h0=hs[i], tol=ac.evi_tol)
            gk.append(g)
        i_k = int(np.argmax(gk))
        pi = policies[i_k]
        gap = gstar - grobs[i_k]
        while t < T and np.all(N < np.maximum(2.0, 2.0 * Nk)):
            a = int(pi[s])
            sn = int(np.searchsorted(cdf[s, a], rng.random()))
            N[s, a] += 1; Nsas[s, a, sn] += 1
            reg += gap
            wrong_time += (gap > 0)
            t += 1
            s = sn
    return dict(reg=reg, K=k, gstar=gstar, grobs=grobs, wrong_time=wrong_time)
