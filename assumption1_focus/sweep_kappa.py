"""sweep_kappa.py -- the condition-number checks (K1..K6) as DATA, not a figure.

Instance-independent facts about kappa_loc / the KL dual, emitted as tidy rows to
kappa.parquet. This is the data-only counterpart of exp_kappa.py; plotting happens
downstream. Every row has a `check` tag and the relevant scan coordinates.
"""
import os, numpy as np, pandas as pd
import core as C, envs
from config import CONFIG

np.seterr(all="ignore")


def sweep():
    kc = CONFIG.kappa
    rows = []

    # K1/K2: divergence of kappa_loc as eta->0, and the Theta(1/log(1/eta)) scalings
    etas = np.logspace(kc.eta_exp_lo, kc.eta_exp_hi, kc.eta_points)
    u = np.array([0.0, 1.0])
    for delta in kc.deltas:
        for e in etas:
            d = C.kl_dual(np.array([e, 1 - e]), u, delta)
            pred = delta / (2 * e * np.log(1 / e) ** 2)
            rows.append(dict(check="K1", delta=float(delta), eta=float(e),
                             kappa=float(d["kappa"]), lam=float(d["lam"]),
                             x_eta=float(d["p"][0]), pred=float(pred)))

    # K3: Lemma 22, kappa >= 1/16 on q=(2eta,1-2eta), u=(0,1/4), eta>=sqrt(8 delta)
    for delta in np.logspace(kc.k3_delta_lo_exp, kc.k3_delta_hi_exp, kc.k3_delta_points):
        lo = np.sqrt(8 * delta)
        for eta in np.linspace(lo, 0.25, kc.k3_eta_points):
            q = np.array([2 * eta, 1 - 2 * eta])
            k = C.kappa_loc(q, np.array([0.0, 0.25]), delta)
            rows.append(dict(check="K3", delta=float(delta), eta=float(eta),
                             kappa=float(k), bound=1 / 16, holds=bool(k >= 1 / 16)))

    # K4: looseness of L_delta vs the true sup kappa_loc over Mbar (span(u)=H_delta)
    S = kc.k4_S
    rng = np.random.default_rng(0)
    for delta in kc.k4_deltas:
        eta = np.sqrt(8 * delta)
        if S * eta > 1:
            continue
        H = 1 / (S * np.sqrt(2 * delta))
        L = C.L_delta_const(S, delta)
        best = 0.0
        for _ in range(kc.k4_samples):
            q = C._project_box_simplex(rng.dirichlet(np.ones(S)), eta)
            v = rng.uniform(0, 1, S); v = v - v.min()
            if v.max() == 0:
                continue
            v = v / v.max() * H
            best = max(best, C.kappa_loc(q, v, delta))
        rows.append(dict(check="K4", delta=float(delta), S=S, H_delta=float(H),
                         sup_kappa=float(best), L_delta=float(L),
                         looseness=float(L / best)))

    # K6: Lemma 24, kappa_{rho_T}(h) >= c_eps/p on the hard instance
    for p in kc.k6_p:
        for eps_ in kc.k6_eps:
            delta = p ** 2 / eps_
            for T in kc.k6_T:
                rho_T = np.sqrt(p) / (4 * np.sqrt(T))
                if rho_T > p:
                    continue
                env = envs.hard_instance(p=p, rho=rho_T, sign=+1)
                _, h = C.robust_policy_eval(env["P"], env["r"], np.array([0, 0, 0]), delta)
                e0, ep, em = np.eye(3)
                qq = lambda th: (1 - 4 * p) * e0 + (2 * p + th) * ep + (2 * p - th) * em
                kmin = min(C.kappa_loc(qq(th), h, delta)
                           for th in np.linspace(-rho_T, rho_T, 11))
                c_eps = 0.5 * (1 - 1 / np.sqrt(2 * eps_)) / (1 + 1 / np.sqrt(2 * eps_))
                rows.append(dict(check="K6", p=float(p), eps=float(eps_), T=float(T),
                                 kappa_rho=float(kmin), bound=float(c_eps / p),
                                 holds=bool(kmin >= c_eps / p - 1e-9)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = CONFIG.sweep.out_dir
    os.makedirs(out, exist_ok=True)
    df = sweep()
    path = os.path.join(out, "kappa.parquet")
    df.to_parquet(path, index=False)
    for chk, g in df.groupby("check"):
        extra = ""
        if "holds" in g and g["holds"].notna().any():
            extra = f"  all hold: {bool(g['holds'].dropna().all())}"
        print(f"{chk}: {len(g):5d} rows{extra}")
    print("wrote", path)
