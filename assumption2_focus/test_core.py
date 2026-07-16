import numpy as np
from scipy.optimize import minimize, linprog
import core as C

rng = np.random.default_rng(0)
FAIL = []

def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL':4s}  {name}  {info}")
    if not ok:
        FAIL.append(name)

# ---------------------------------------------------------------- 1. dual solver
def sigma_direct(q, u, delta):
    n = len(q)
    def obj(p): return p @ u
    def kl(p):
        p = np.clip(p, 1e-300, None)
        return delta - np.sum(p * np.log(p / q))
    cons = [dict(type="eq", fun=lambda p: p.sum() - 1.0),
            dict(type="ineq", fun=kl)]
    best = np.inf
    for _ in range(4):
        x0 = rng.dirichlet(np.ones(n))
        x0 = 0.5 * x0 + 0.5 * q
        res = minimize(obj, x0, constraints=cons,
                       bounds=[(0, 1)] * n, method="SLSQP",
                       options=dict(maxiter=500, ftol=1e-12))
        if res.success:
            best = min(best, res.fun)
    return best

errs = []
for _ in range(40):
    n = rng.integers(2, 6)
    q = rng.dirichlet(np.ones(n) * 2.0)
    q = np.maximum(q, 0.02); q /= q.sum()
    u = rng.uniform(0, 1, n)
    delta = float(rng.uniform(1e-4, 0.05))
    errs.append(abs(C.sigma_delta(q, u, delta) - sigma_direct(q, u, delta)))
check("kl_dual vs SLSQP primal", max(errs) < 2e-6, f"max abs err = {max(errs):.2e}")

# ---------------------------------------------------------------- 2. greedy LP
def lp_min(phat, beta, c, eta):
    """min c^T q  s.t. q in Delta, ||q-phat||_1 <= beta, q >= eta  (exact LP)."""
    n = len(phat)
    # vars: q (n), z (n) with z >= |q - phat|
    Cobj = np.concatenate([c, np.zeros(n)])
    Aub, bub = [], []
    for i in range(n):
        row = np.zeros(2 * n); row[i] = 1.0; row[n + i] = -1.0
        Aub.append(row); bub.append(phat[i])
        row = np.zeros(2 * n); row[i] = -1.0; row[n + i] = -1.0
        Aub.append(row); bub.append(-phat[i])
    row = np.zeros(2 * n); row[n:] = 1.0
    Aub.append(row); bub.append(beta)
    Aeq = np.zeros((1, 2 * n)); Aeq[0, :n] = 1.0
    bnds = [(eta, 1.0)] * n + [(0, None)] * n
    res = linprog(Cobj, A_ub=np.array(Aub), b_ub=np.array(bub),
                  A_eq=Aeq, b_eq=[1.0], bounds=bnds, method="highs")
    return res

# 2a. greedy maximiser of q^T u matches the LP
errs = []
for _ in range(200):
    n = int(rng.integers(2, 6))
    eta = float(rng.uniform(0.0, 0.9 / n))
    phat = rng.dirichlet(np.ones(n))
    beta = float(rng.uniform(0.0, 1.5))
    u = rng.uniform(0, 1, n)
    q = C.optimistic_row(phat, beta, u, eta)
    res = lp_min(phat, beta, -u, eta)
    if not res.success:
        continue
    feas = (q.min() >= eta - 1e-9 and abs(q.sum() - 1) < 1e-9
            and np.abs(q - phat).sum() <= beta + 1e-8)
    errs.append((abs(q @ u - (-res.fun)), feas))
check("optimistic_row == LP optimum", max(e for e, _ in errs) < 1e-7,
      f"max gap = {max(e for e,_ in errs):.2e}")
check("optimistic_row feasible", all(f for _, f in errs))

# 2b. THE key structural claim: the minimiser of sum_j q_j exp(-u_j/lam)
#     over C is the SAME q* for every lam>0  (=> outer dual stays concave)
worst = 0.0
for _ in range(120):
    n = int(rng.integers(2, 6))
    eta = float(rng.uniform(0.0, 0.9 / n))
    phat = rng.dirichlet(np.ones(n))
    beta = float(rng.uniform(0.0, 1.2))
    u = rng.uniform(0, 1, n)
    qstar = C.optimistic_row(phat, beta, u, eta)
    for lam in [0.01, 0.05, 0.2, 1.0, 5.0, 50.0]:
        c = np.exp(-u / lam)
        res = lp_min(phat, beta, c, eta)
        if res.success:
            worst = max(worst, abs(qstar @ c - res.fun))
check("q* independent of lambda (greedy == per-lambda LP)", worst < 1e-7,
      f"max gap = {worst:.2e}")

# ---------------------------------------------------------------- 3. kappa_loc
# kappa_loc should equal the local L1 sensitivity, realised by moving mass
# from argmin(ell*) to argmax(ell*).
errs = []
for _ in range(60):
    n = int(rng.integers(2, 5))
    q = rng.dirichlet(np.ones(n) * 3.0); q = np.maximum(q, 0.05); q /= q.sum()
    u = rng.uniform(0, 1, n)
    delta = float(rng.uniform(1e-4, 0.02))
    d = C.kl_dual(q, u, delta)
    ell = d["p"] / q
    imax, imin = int(np.argmax(ell)), int(np.argmin(ell))
    eps = 1e-6
    dvec = np.zeros(n); dvec[imax] += eps / 2; dvec[imin] -= eps / 2
    fd = abs(C.sigma_delta(q + dvec, u, delta) - d["sigma"]) / eps
    # also confirm no direction beats it
    best_other = 0.0
    for i in range(n):
        for j in range(n):
            if i == j: continue
            dv = np.zeros(n); dv[i] += eps / 2; dv[j] -= eps / 2
            if (q + dv).min() <= 0: continue
            best_other = max(best_other,
                abs(C.sigma_delta(q + dv, u, delta) - d["sigma"]) / eps)
    errs.append((abs(fd - d["kappa"]), best_other - d["kappa"]))
check("kappa_loc == finite-diff L1 sensitivity",
      max(a for a, _ in errs) < 5e-4, f"max err = {max(a for a,_ in errs):.2e}")
check("kappa_loc is the SUP over directions",
      max(b for _, b in errs) < 5e-4, f"max excess = {max(b for _,b in errs):.2e}")

# ---------------------------------------------------------------- 4. contraction
# span(L u - L v) <= (1 - |S| sqrt(2 delta)) span(u - v)   on Mbar
S, A = 3, 2
delta = 0.005
eta = np.sqrt(8 * delta)
rate = 1 - S * np.sqrt(2 * delta)
viol = 0.0
for _ in range(300):
    P = np.stack([[C._project_box_simplex(rng.dirichlet(np.ones(S)), eta)
                   for _ in range(A)] for _ in range(S)])
    r = rng.uniform(0, 1, (S, A))
    u = rng.uniform(-5, 5, S); v = rng.uniform(-5, 5, S)
    Lu = np.array([max(r[s, a] + C.sigma_delta(P[s, a], u, delta) for a in range(A)) for s in range(S)])
    Lv = np.array([max(r[s, a] + C.sigma_delta(P[s, a], v, delta) for a in range(A)) for s in range(S)])
    lhs = C._span(Lu - Lv); rhs = rate * C._span(u - v)
    viol = max(viol, lhs - rhs)
check(f"span contraction rate <= {rate:.3f}", viol < 1e-9, f"max violation = {viol:.2e}")

# ---------------------------------------------------------------- 5. span(h) bound
H_delta = 1.0 / (S * np.sqrt(2 * delta))
spans = []
for _ in range(60):
    P = np.stack([[C._project_box_simplex(rng.dirichlet(np.ones(S)), eta)
                   for _ in range(A)] for _ in range(S)])
    r = rng.uniform(0, 1, (S, A))
    g, h, _ = C.robust_vi_nominal(P, r, delta)
    spans.append(C._span(h))
check(f"span(h*) <= H_delta = {H_delta:.3f}", max(spans) <= H_delta + 1e-8,
      f"max span(h*) = {max(spans):.4f}  (bound is {H_delta/max(spans):.1f}x loose)")

# ---------------------------------------------------------------- 6. optimism
# On P in C_k, the extended fixed-point gain must dominate g*_rob
gaps = []
for _ in range(40):
    P = np.stack([[C._project_box_simplex(rng.dirichlet(np.ones(S)), eta)
                   for _ in range(A)] for _ in range(S)])
    r = rng.uniform(0, 1, (S, A))
    gstar, _, _ = C.robust_vi_nominal(P, r, delta)
    beta = np.full((S, A), float(rng.uniform(0.02, 0.6)))
    phat = np.stack([[C._project_box_simplex(
        np.abs(P[s, a] + rng.normal(0, 0.01, S)) / np.abs(P[s, a] + rng.normal(0, 0.01, S)).sum(), eta)
        for a in range(A)] for s in range(S)])
    # only keep instances where P is genuinely inside C_k
    if np.max(np.abs(phat - P).sum(-1) - beta) > 0:
        continue
    gk, _, _, _ = C.robust_evi(phat, beta, r, delta, eta)
    gaps.append(gk - gstar)
check("optimism: g_k >= g*_rob when P in C_k", min(gaps) > -1e-7,
      f"min(g_k - g*) = {min(gaps):.2e}, n={len(gaps)}")

print("\n" + ("ALL PASS" if not FAIL else f"FAILURES: {FAIL}"))
