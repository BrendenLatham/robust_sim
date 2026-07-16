"""driver.py -- run the whole sweep, data only. Parallel, resume-safe.

Each INSTANCE is one work unit: build env, compute static + shift rows, run all
its trajectory jobs, write ONE shard (data/shards/<instance_id>.pkl). The driver
skips instances whose shard already exists, so a killed run resumes for free.
consolidate.py then merges shards into parquet tables.

Usage:
    python driver.py               # run everything, CONFIG.sweep.n_workers procs
    python driver.py --limit 5     # first 5 instances (smoke test)
    python driver.py --serial      # no multiprocessing (debug)
"""
import os, sys, json, pickle, time, argparse
import numpy as np
import benchmark_envs as B
import simulate as sim
from config import CONFIG
from jobgrid import instance_specs


def build_env(spec):
    """Instantiate the env described by a spec. Every family is Assumption 2."""
    p = dict(spec["params"])
    fam = spec["family"]
    eps = spec["eps"]
    if fam == "hard":
        # Thm 13: one instance per (horizon, sign), rho = rho(T).
        T = p["rho_of_T"]
        frak_p = p.get("p", CONFIG.sweep.hard_p)
        rho = np.sqrt(frak_p) / (4 * np.sqrt(T))
        return B.build("hard", rho=rho, sign=p.get("sign", +1), p=frak_p, eps=eps)
    if fam == "relaxed":
        return B.build("relaxed", eps=eps)
    p.update(regime="relaxed", delta=0.005, eps=eps,
             p_and=CONFIG.sweep.p_and_target)
    return B.build(fam, **p)


def run_instance(spec):
    """One instance: static record, shift curves, and all its trajectory jobs."""
    sw = CONFIG.sweep
    env = build_env(spec)
    eps = spec["eps"]
    delta = float(env.get("delta_used", 0.005))
    static = sim.instance_static(env, delta, eps=eps, regime="relaxed")
    static.update(instance_id=spec["instance_id"], family=spec["family"],
                  eps=float(eps),
                  **{f"param_{k}": v for k, v in spec["params"].items()})

    # Doeblin constants: computed once, reused by every job on this instance.
    m_and = static.get("m_and")
    p_and_doeblin = static.get("p_and_doeblin")
    lo = float(np.sqrt(eps * delta))

    # deployment-shift curves for the analytic policies
    dgrid = np.linspace(0, sw.shift_mult * delta, sw.shift_points)
    pols = {"pi_rob_star": static["pi_rob"], "pi_nom_star": static["pi_nom"]}
    shift = sim.shift_curves(env, delta, dgrid, pols)

    episodes, timeseries, runs = [], [], []
    online_mix = {}
    for job in spec["jobs"]:
        out = sim.run_job(env=env, delta=delta, T=job["T"], algo=job["algo"],
                          traj_seed=job["traj_seed"], n_checkpoints=sw.n_checkpoints,
                          eps=eps, lo=lo, m_and=m_and, p_and=p_and_doeblin,
                          log_bound_chain=sw.log_bound_chain)
        jid = f"{spec['instance_id']}_{job['algo']}_{job['T']}_{job['traj_seed']}"
        for e in out["episodes"]:
            e.update(job_id=jid); episodes.append(e)
        for c in out["timeseries"]:
            c.update(job_id=jid); timeseries.append(c)
        runs.append(dict(job_id=jid, instance_id=spec["instance_id"],
                         algo=job["algo"], traj_seed=job["traj_seed"],
                         T=job["T"], **out["summary"]))
        if sw.shift_online and job["T"] == max(j["T"] for j in spec["jobs"]):
            key = job["algo"]
            tot = sum(pt["steps"] for pt in out["pol_time"])
            acc = online_mix.setdefault(key, np.zeros(len(dgrid)))
            for pt in out["pol_time"]:
                c = sim.shift_curves(env, delta, dgrid, {"x": pt["policy"]})
                acc += (pt["steps"] / tot) * np.array([r["worst_case_gain"] for r in c])
            online_mix[key + "_n"] = online_mix.get(key + "_n", 0) + 1

    for key, acc in list(online_mix.items()):
        if key.endswith("_n"):
            continue
        n = online_mix[key + "_n"]
        src_name = {"relaxed": "alg2_online", "nominal": "ucrl2_online"}.get(
            key, key + "_online")
        for dp, g in zip(dgrid, acc / n):
            shift.append(dict(policy_source=src_name, delta_prime=float(dp),
                              worst_case_gain=float(g)))
    for row in shift:
        row["instance_id"] = spec["instance_id"]

    return dict(static=static, shift=shift, episodes=episodes,
                timeseries=timeseries, runs=runs)


def _worker(spec, shard_dir):
    import numpy as _np
    _np.seterr(all="ignore")
    path = os.path.join(shard_dir, spec["instance_id"] + ".pkl")
    if os.path.exists(path):
        return ("skip", spec["instance_id"])
    t0 = time.time()
    bundle = run_instance(spec)
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    return ("done", spec["instance_id"], round(time.time() - t0, 1), len(bundle["runs"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--serial", action="store_true")
    args = ap.parse_args()
    CONFIG.validate()
    sw = CONFIG.sweep
    out = sw.out_dir
    shard_dir = os.path.join(out, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    json.dump(_config_dump(), open(os.path.join(out, "run_config.json"), "w"), indent=1)

    specs, skipped = instance_specs()
    json.dump(skipped, open(os.path.join(out, "skipped.json"), "w"), indent=1)
    if args.limit:
        specs = specs[:args.limit]
    print(f"{len(specs)} instances to run "
          f"({sum(len(s['jobs']) for s in specs)} jobs); shards -> {shard_dir}")

    t0 = time.time()
    if args.serial:
        for i, s in enumerate(specs):
            r = _worker(s, shard_dir)
            print(f"[{i+1}/{len(specs)}] {r}")
    else:
        from multiprocessing import Pool
        nw = sw.n_workers or os.cpu_count()
        with Pool(nw) as pool:
            results = [pool.apply_async(_worker, (s, shard_dir)) for s in specs]
            for i, res in enumerate(results):
                r = res.get()
                if (i + 1) % 10 == 0 or r[0] == "done":
                    print(f"[{i+1}/{len(specs)}] {r}", flush=True)
    print(f"all instances complete in {time.time()-t0:.0f}s")


def _config_dump():
    import dataclasses
    def rec(o):
        if dataclasses.is_dataclass(o):
            return {k: rec(v) for k, v in dataclasses.asdict(o).items()}
        return o
    return rec(CONFIG)


if __name__ == "__main__":
    main()
