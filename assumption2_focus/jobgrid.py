"""Enumerate the Assumption-2 job grid from CONFIG.sweep.

Pure except for the Doeblin check, which builds each candidate kernel to verify
it. Instances failing Assumption 2 are DROPPED with a recorded reason rather than
silently simulated -- the previous run's entire Garnet ensemble used
b = ceil(0.5 S), below the Doeblin threshold, and so never satisfied the
assumption it was meant to test.
"""
import hashlib, json, math
import numpy as np

from config import CONFIG


def _hash(d):
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def b_min(S, A):
    """Doeblin branching threshold: psi(.)>0 needs the intersection of the |A|
    action supports nonempty, roughly |A|(|S|-b) < |S|."""
    return int(math.ceil(S * (A - 1) / A))


def _check_doeblin(family, params, eps):
    """Build the candidate; return (ok, info)."""
    import core as C
    import benchmark_envs as B
    kw = dict(params)
    kw.update(regime="relaxed", delta=0.005, eps=eps,
              p_and=CONFIG.sweep.p_and_target)
    try:
        env = B.build(family, **kw)
    except ValueError as e:
        return False, dict(reason=f"build failed: {str(e)[:70]}")
    m, p, frak_p = C.doeblin_constants(env["P"], m_max=CONFIG.sweep.max_doeblin_m)
    if m is None:
        return False, dict(reason=f"not (m,p)-Doeblin psi>0 for m<={CONFIG.sweep.max_doeblin_m}")
    if env["eps_eff"] <= 2.0:
        return False, dict(reason=f"eps_eff={env['eps_eff']:.3f} <= 2")
    return True, dict(m_and=int(m), p_and=float(p), frak_p_and=float(frak_p),
                      delta=float(env["delta_used"]), eps_eff=float(env["eps_eff"]))


def instance_specs(verify=True):
    sw = CONFIG.sweep
    specs, skipped = [], []

    def add(family, params, eps, horizons_override=None, nseed=None):
        base = dict(family=family, regime="relaxed", params=params, eps=eps)
        iid = _hash(base)
        jobs = []
        horizons = horizons_override if horizons_override is not None else sw.horizons
        n = nseed if nseed is not None else sw.traj_seeds
        for T in horizons:
            for algo in sw.algos:
                for seed in range(n):
                    jobs.append(dict(algo=algo, T=int(T), traj_seed=int(seed)))
        specs.append(dict(instance_id=iid, family=family, regime="relaxed",
                          params=params, eps=float(eps), jobs=jobs))

    for eps in sw.eps_values:
        if "garnet" in sw.families:
            for S in sw.garnet_S:
                for A in sw.garnet_A:
                    bm = b_min(S, A)
                    bs = sorted({(S if o is None else min(S, bm + o))
                                 for o in sw.garnet_b_offsets})
                    for b in bs:
                        for inst in range(sw.n_instances):
                            params = dict(S=int(S), A=int(A), b=int(b),
                                          instance_seed=int(inst),
                                          dirichlet_alpha=sw.dirichlet_alpha,
                                          r_sparsity=sw.r_sparsity)
                            if verify:
                                ok, info = _check_doeblin("garnet", params, eps)
                                if not ok:
                                    skipped.append(dict(family="garnet", S=S, A=A,
                                                        b=b, b_min=bm, eps=eps,
                                                        instance_seed=inst, **info))
                                    continue
                            add("garnet", params, eps)

        # Thm 13 is MINIMAX: one instance per (horizon, sign), rho = rho(T).
        if "hard" in sw.families:
            # Thm 13 fixes an EVEN m_and >= 2. envs.hard_instance implements the
            # m_and = 2 instantiation (chains empty, frak_m = 0); the general
            # construction needs the c^+/c^- chains, which are not built here.
            if sw.hard_m_and != 2:
                raise NotImplementedError(
                    f"hard_m_and={sw.hard_m_and}: only m_and=2 is implemented "
                    f"(envs.hard_instance has no c^+/c^- chains)")
            for T in sw.horizons:
                for sign in (+1, -1):
                    add("hard", dict(rho_of_T=int(T), sign=int(sign),
                                     p=sw.hard_p, m_and=sw.hard_m_and),
                        eps, horizons_override=[int(T)], nseed=sw.hard_seeds)

        if "relaxed" in sw.families:
            add("relaxed", dict(), eps)

        if "riverswim" in sw.families:
            for n in sw.riverswim_n:
                params = dict(n=int(n))
                if verify:
                    ok, info = _check_doeblin("riverswim", params, eps)
                    if not ok:
                        skipped.append(dict(family="riverswim", n=n, eps=eps, **info)); continue
                add("riverswim", params, eps)
        if "sixarms" in sw.families:
            for na in sw.sixarms_arms:
                params = dict(n_arms=int(na))
                if verify:
                    ok, info = _check_doeblin("sixarms", params, eps)
                    if not ok:
                        skipped.append(dict(family="sixarms", n_arms=na, eps=eps, **info)); continue
                add("sixarms", params, eps)

    return specs, skipped


if __name__ == "__main__":
    import sys
    from collections import Counter
    specs, skipped = instance_specs(verify="--fast" not in sys.argv)
    njobs = sum(len(s["jobs"]) for s in specs)
    steps = sum(j["T"] for s in specs for j in s["jobs"])
    print(f"{len(specs)} instances, {njobs:,} trajectory jobs, {len(skipped)} skipped")
    print(f"estimated job-steps (sum of T): {steps:.3e}")
    print("\ninstances by family:", dict(Counter(s["family"] for s in specs)))
    print("instances by eps   :", dict(Counter(s["eps"] for s in specs)))
    if skipped:
        print(f"\nskipped ({len(skipped)}):")
        for k, v in Counter(s.get("reason", "?")[:58] for s in skipped).most_common():
            print(f"  {v:4d}  {k}")
        gc = Counter((s.get("S"), s.get("A"), s.get("b")) for s in skipped
                     if s["family"] == "garnet")
        if gc:
            print("  garnet skips by (S,A,b):")
            for k, v in sorted(gc.items(), key=lambda x: -x[1])[:8]:
                print(f"    S={k[0]} A={k[1]} b={k[2]}: {v}")
