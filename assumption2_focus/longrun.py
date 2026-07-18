"""longrun.py -- targeted long-horizon probe of the sqrt(T) turnover.

The main sweep caps at T=1.6e5. On reversing Garnet the turnover to sqrt(T) sits
near 1/margin^2, which for small margins is past that cap -- so regret there looks
linear. This probes a FEW instances at horizons chosen from each instance's own
margin, to show the turnover appears where theory predicts.

Pick instances by reversal margin (identification difficulty ~ 1/margin^2), set
each horizon to clear its own turnover with headroom, run a few seeds, dump parquet.

    python longrun.py                 # default: 3 margin bands, auto horizons
    python longrun.py --seeds 8
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import core as C
import benchmark_envs as B

np.seterr(all="ignore")


def find_instances(eps=2.5, n_per_band=1, seed0=0, scan=1200):
    """Scan random Garnets for reversing instances, grouped into margin bands."""
    bands = {"hi": (1.5e-3, 1e-1), "mid": (5e-4, 1.5e-3), "lo": (1e-4, 5e-4)}
    found = {k: [] for k in bands}
    S, A = 8, 2
    bmin = int(np.ceil(S * (A - 1) / A))
    for sd in range(seed0, seed0 + scan):
        for b in (bmin + 1, S):
            env = B.build("garnet", regime="relaxed", delta=0.005, eps=eps,
                          p_and=0.10, S=S, A=A, b=b, instance_seed=sd)
            d = env["delta_used"]
            m_and, p_and, frak_p = C.doeblin_constants(env["P"])
            if m_and is None:
                continue
            _, _, pr = C.robust_vi_nominal(env["P"], env["r"], d)
            _, _, pn = C.nominal_opt(env["P"], env["r"])
            if np.array_equal(pr, pn):
                continue
            marg = C.robust_vi_nominal(env["P"], env["r"], d)[0] - \
                C.robust_policy_eval(env["P"], env["r"], pn, d)[0]
            if marg <= 1e-8:
                continue
            for band, (lo, hi) in bands.items():
                if lo <= marg < hi and len(found[band]) < n_per_band:
                    found[band].append(dict(instance_seed=sd, b=b, S=S, A=A,
                                            eps=eps, delta=float(d), margin=float(marg),
                                            m_and=int(m_and), p_and=float(p_and),
                                            frak_p=float(frak_p), band=band))
        if all(len(v) >= n_per_band for v in found.values()):
            break
    out = [x for v in found.values() for x in v]
    for r in out:
        # horizon = 50x the identification estimate, capped for sanity
        r["T"] = int(min(2e8, max(2e5, 50.0 / r["margin"] ** 2)))
    return out


def run_one(spec, seed, checkpoints=300):
    env = B.build("garnet", regime="relaxed", delta=0.005, eps=spec["eps"],
                  p_and=0.10, S=spec["S"], A=spec["A"], b=spec["b"],
                  instance_seed=spec["instance_seed"])
    d = env["delta_used"]; lo = np.sqrt(spec["eps"] * d)
    P, r, S, A = env["P"], env["r"], env["S"], env["A"]
    supp = P > 0
    _, _, pi_star = C.robust_vi_nominal(P, r, d)
    gstar = C.robust_policy_eval(P, r, pi_star, d)[0]
    grob = {}
    def g_of(pi):
        k = tuple(pi)
        if k not in grob:
            grob[k] = C.robust_policy_eval(P, r, np.array(k), d)[0]
        return grob[k]

    T = spec["T"]
    cps = set(np.unique(np.round(np.geomspace(1, T, checkpoints)).astype(int)))
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(P, axis=2)
    N = np.zeros((S, A)); Nsas = np.zeros((S, A, S))
    s = 0; t = 0; k = 0; h = np.zeros(S); reg = 0.0
    alpha = 1.0 / T
    rows = []
    while t < T:
        k += 1
        Nk = N.copy()
        phat = np.where(Nk[:, :, None] > 0, Nsas / np.maximum(Nk[:, :, None], 1.0), 0.0)
        for ss in range(S):
            for aa in range(A):
                if Nk[ss, aa] == 0 or phat[ss, aa].sum() == 0:
                    phat[ss, aa] = supp[ss, aa] / supp[ss, aa].sum()
        beta = C.beta_prime(Nk, k, S, A, alpha)
        gk, h, pi, _ = C.robust_evi_supp(phat, beta, r, d, lo, supp, h0=h, tol=1e-9)
        gap = gstar - g_of(pi)
        while t < T and np.all(N < np.maximum(2.0, 2.0 * Nk)):
            a = int(pi[s]); sn = int(np.searchsorted(cdf[s, a], rng.random()))
            N[s, a] += 1; Nsas[s, a, sn] += 1
            reg += gap; t += 1
            if t in cps:
                rows.append(dict(t=t, reg_pol=reg, k=k))
            s = sn
    df = pd.DataFrame(rows)
    df["instance_seed"] = spec["instance_seed"]; df["band"] = spec["band"]
    df["margin"] = spec["margin"]; df["seed"] = seed; df["T"] = T
    df["m_and"] = spec["m_and"]; df["turnover_est"] = 1.0 / spec["margin"] ** 2
    return df


def _job(args):
    """One (spec, seed) unit of work -- top-level so it pickles for Pool."""
    import numpy as _np
    _np.seterr(all="ignore")
    spec, seed = args
    t0 = time.time()
    df = run_one(spec, seed)
    return (spec["band"], spec["instance_seed"], seed, spec["T"],
            float(df.reg_pol.iloc[-1]), round(time.time() - t0, 1), df)


if __name__ == "__main__":
    import os as _os
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--bands", default="hi,mid,lo",
                    help="comma list of bands to run (e.g. hi,mid)")
    ap.add_argument("--workers", type=int, default=0, help="0 => all cores")
    ap.add_argument("--out", default="longrun")
    args = ap.parse_args()
    _os.makedirs(args.out, exist_ok=True)
    want = set(args.bands.split(","))

    print("scanning for reversing instances by margin band...", flush=True)
    specs = [s for s in find_instances() if s["band"] in want]
    for s in specs:
        print(f"  {s['band']:3s}: seed={s['instance_seed']} margin={s['margin']:.2e} "
              f"m_and={s['m_and']} -> horizon T={s['T']:.0e} "
              f"(turnover est {1/s['margin']**2:.1e})", flush=True)
    json.dump(specs, open(_os.path.join(args.out, "specs.json"), "w"), indent=1)

    # build the (spec, seed) job list; longest horizons first so they start early
    jobs = [(s, sd) for s in specs for sd in range(args.seeds)]
    jobs.sort(key=lambda x: -x[0]["T"])
    nw = args.workers or _os.cpu_count()
    print(f"\n{len(jobs)} jobs across {nw} workers "
          f"(longest horizon {max(s['T'] for s in specs):.0e})\n", flush=True)

    done, results = [], []
    t0 = time.time()
    with Pool(nw) as pool:
        for i, (band, iseed, seed, T, final, secs, df) in enumerate(
                pool.imap_unordered(_job, jobs), 1):
            results.append(df)
            print(f"[{i}/{len(jobs)}] {band} inst={iseed} seed={seed} "
                  f"T={T:.0e} done in {secs}s, final reg={final:.1f}", flush=True)
            # checkpoint after every job so a dropped pod keeps finished work
            pd.concat(results).to_parquet(
                _os.path.join(args.out, "longrun.parquet"), index=False)
    print(f"\nall {len(jobs)} jobs done in {time.time()-t0:.0f}s "
          f"-> {_os.path.join(args.out, 'longrun.parquet')}", flush=True)
