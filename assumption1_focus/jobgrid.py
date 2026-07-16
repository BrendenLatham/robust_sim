"""Enumerate the job grid from CONFIG.sweep. Pure: no I/O, no simulation.

Produces a list of 'instance specs'. Each instance spec fully determines an env
plus the list of trajectory jobs to run on it. Admissibility is enforced here:
inadmissible combos are dropped with a recorded reason (see `skipped`).
"""
import hashlib, json, math
import numpy as np
from config import CONFIG


def _hash(d):
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _delta_for(regime, S, sw):
    if regime == "assumption1":
        ceil = 1.0 / (8 * S * S)
        return min(sw.delta_assumption1, sw.delta_cap_frac * ceil)
    return None   # relaxed: computed from the built instance's p_min


def instance_specs():
    """Return (specs, skipped). Each spec is a dict describing one instance and
    its trajectory jobs; env is built later (in the worker) from `family`+`params`."""
    sw = CONFIG.sweep
    specs, skipped = [], []

    def add(family, regime, params, delta, note="", horizons_override=None):
        base = dict(family=family, regime=regime, params=params, delta=delta)
        iid = _hash(base)
        # trajectory jobs. assumption1 regime -> robust + nominal online.
        # relaxed regime -> the Extensions algorithm (support-restricted robust
        # EVI), which is polynomial-time, so it runs on every relaxed instance
        # regardless of |S|, |A|.
        jobs = []
        if regime == "assumption1":
            algos = list(sw.algos)
        else:
            algos = ["relaxed"]
        horizons = horizons_override if horizons_override is not None else sw.horizons
        for T in horizons:
            for algo in algos:
                nseed = sw.hard_seeds if family == "hard" else sw.traj_seeds
                for seed in range(nseed):
                    jobs.append(dict(algo=algo, T=int(T), traj_seed=int(seed)))
        specs.append(dict(instance_id=iid, family=family, regime=regime,
                          params=params, delta=delta, note=note, jobs=jobs))

    for family in sw.families:
        for regime in sw.regimes:
            # paper instances have fixed topology; benchmarks/garnet sweep sizes
            if family in ("assumption1", "relaxed", "hard"):
                if family == "assumption1" and regime != "assumption1":
                    continue
                if family == "relaxed" and regime != "relaxed":
                    continue
                if family == "hard" and regime != "relaxed":
                    continue
                if family == "hard":
                    # Thm 13 is minimax: each horizon T needs its OWN instance
                    # with rho = rho(T), both signs. The rate is max over
                    # (sign, seed) at each T. So one instance per (T, sign),
                    # each running ONLY its horizon.
                    for T in sw.horizons:
                        for sign in (+1, -1):
                            add("hard", "relaxed",
                                dict(rho_of_T=int(T), sign=int(sign)),
                                float(CONFIG.hard.delta),
                                horizons_override=[int(T)])
                    continue
                d = (CONFIG.assumption1.delta if family == "assumption1"
                     else CONFIG.relaxed.delta)
                add(family, regime, dict(), float(d))
                continue

            if family == "riverswim":
                for n in sw.riverswim_n:
                    d = _delta_for(regime, n, sw)
                    add(family, regime, dict(n=int(n)), d)
            elif family == "sixarms":
                for na in sw.sixarms_arms:
                    S = na + 1
                    d = _delta_for(regime, S, sw)
                    add(family, regime, dict(n_arms=int(na)), d)
            elif family == "garnet":
                for S in sw.garnet_S:
                    for A in sw.garnet_A:
                        d = _delta_for(regime, S, sw)
                        if regime == "assumption1" and d is not None and \
                           8 * S * S * d > 1 + 1e-9:
                            skipped.append(dict(family=family, S=S, A=A,
                                reason="delta>1/(8S^2)")); continue
                        b = None if regime == "assumption1" else \
                            max(2, math.ceil(sw.garnet_b_frac * S))
                        for inst in range(sw.n_instances):
                            add(family, regime,
                                dict(S=int(S), A=int(A), b=b,
                                     instance_seed=int(inst)), d)
    return specs, skipped


if __name__ == "__main__":
    specs, skipped = instance_specs()
    njobs = sum(len(s["jobs"]) for s in specs)
    print(f"{len(specs)} instances, {njobs} trajectory jobs, {len(skipped)} skipped combos")
    from collections import Counter
    fam = Counter(s["family"] for s in specs)
    print("instances by family:", dict(fam))
    print("est. job-steps (sum over jobs of T):",
          f"{sum(j['T'] for s in specs for j in s['jobs']):.2e}")
