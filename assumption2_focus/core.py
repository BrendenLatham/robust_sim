"""
core.py -- Distributionally Robust Online RL in Average-Reward MDPs
SA-rectangular KL uncertainty sets.

Conventions match the paper:
    sigma_delta(q,u) = min { p^T u : KL(p||q) <= delta }
                     = sup_{lam>0} { -lam*delta - lam*log( sum_j q_j exp(-u_j/lam) ) }
    kappa_loc(q,u,delta) = (lam*/2) * span(p*/q)
    C_k = { Q : ||q_{sa} - phat_{sa}||_1 <= beta_k(s,a) } cap Mbar
    Mbar = { Q : eta_Q >= sqrt(8 delta) }
"""
import numpy as np
from scipy.optimize import brentq

# --------------------------------------------------------------------------
# 1.  KL dual solver
# --------------------------------------------------------------------------

def kl_dual(q, u, delta, tol=1e-13, max_iter=200):
    """
    Solve sigma_delta(q,u) via the dual.  Returns dict with
        sigma, lam (=lambda*), t (=1/lam), p (primal optimizer), kappa, active.

    Uses t = 1/lam.  With p(t) propto q * exp(-t u),
        g(t) := KL(p(t)||q) = -t * p(t)^T u - log Z(t),   Z(t) = sum q e^{-t u}
    g(0)=0, g'(t) = t * Var_{p(t)}(u) >= 0, so g is nondecreasing.
    Solve g(t) = delta by bisection.  If g(inf) = -log q(argmin u) <= delta the
    KL constraint is inactive at the vertex and sigma = min_{supp} u (lam* = 0).
    """
    q = np.asarray(q, dtype=float)
    u = np.asarray(u, dtype=float)
    supp = q > 0
    qs, us = q[supp], u[supp]

    if us.max() - us.min() < 1e-14:                       # u constant on supp(q)
        return dict(sigma=float(qs @ us), lam=np.inf, t=0.0,
                    p=q.copy(), kappa=0.0, active=False)

    # value at t -> infinity
    umin = us.min()
    mass_argmin = qs[us <= umin + 1e-14].sum()
    if -np.log(mass_argmin) <= delta:                     # constraint slack at vertex
        p = np.zeros_like(q)
        idx = np.where(supp)[0][us <= umin + 1e-14]
        p[idx] = q[idx] / mass_argmin
        return dict(sigma=float(umin), lam=0.0, t=np.inf,
                    p=p, kappa=np.inf, active=False)

    def _pt(t):
        z = -t * (us - us.min())            # shift for stability
        w = qs * np.exp(z)
        return w / w.sum()

    def g(t):
        if t == 0.0:
            return 0.0
        z = -t * us
        m = z.max()
        Z = np.exp(m) * np.sum(qs * np.exp(z - m))
        p = _pt(t)
        return float(-t * (p @ us) - np.log(Z))

    lo, hi = 0.0, 1.0
    while g(hi) < delta:
        lo = hi
        hi *= 2.0
        if hi > 1e12:
            break
    # Degenerate bracket: for numerically tiny delta the ball is a point and
    # g(lo), g(hi) can share a sign. The adversary cannot move q, so return the
    # nominal value with a finite-difference kappa (still exact to first order).
    if g(lo) - delta > 0 or g(hi) - delta < 0:
        p = q.copy()
        # local sensitivity at the (near-zero) optimal t: use the smallest t with
        # g(t)~delta if reachable, else fall back to lam from a tiny probe.
        t_probe = min(hi, 1e6)
        lam = 1.0 / t_probe if t_probe > 0 else 0.0
        ell = _pt(t_probe) / qs
        kappa = 0.5 * lam * (ell.max() - ell.min())
        return dict(sigma=float(qs @ us), lam=lam, t=t_probe,
                    p=p, kappa=float(kappa), active=False)
    # g is continuous and increasing on [lo,hi] with g(lo)<delta<=g(hi):
    # Brent needs ~10 evaluations where bisection needs ~50.
    t = brentq(lambda x: g(x) - delta, lo, hi, xtol=tol, rtol=1e-14, maxiter=max_iter)
    lam = 1.0 / t
    p = np.zeros_like(q)
    p[supp] = _pt(t)
    sigma = float(p @ u)

    ell = p[supp] / qs
    kappa = 0.5 * lam * (ell.max() - ell.min())
    return dict(sigma=sigma, lam=lam, t=t, p=p, kappa=float(kappa), active=True)


def sigma_delta(q, u, delta):
    return kl_dual(q, u, delta)["sigma"]


def kappa_loc(q, u, delta):
    return kl_dual(q, u, delta)["kappa"]


# --------------------------------------------------------------------------
# 2.  Inner maximisation over the L1 confidence ball intersect Mbar
# --------------------------------------------------------------------------

def optimistic_row(phat, beta, u, eta):
    """
    argmax_{q} q^T u   s.t.  q in Delta,  ||q - phat||_1 <= beta,  q >= eta.

    KEY FACT (used by extended_sigma):  for c_j = exp(-u_j/lam) the ordering of c
    is the reverse ordering of u for EVERY lam>0, so the LP
        min_{q in C} sum_j q_j c_j
    has the same greedy solution for all lam.  Hence the maximiser of
    sigma_delta(q,u) over C is this single q*, independent of lam.
    """
    phat = np.asarray(phat, dtype=float)
    u = np.asarray(u, dtype=float)
    n = len(phat)
    TOL = 1e-14
    cap = 1.0 - (n - 1) * eta

    # -- stage 0: forced increases to meet the box q >= eta (min L1 repair)
    q = np.maximum(phat, eta)
    excess = q.sum() - 1.0
    dn = np.argsort(u, kind="stable")            # ascending u
    up = np.argsort(-u, kind="stable")           # descending u
    for j in dn:                                 # strip excess from lowest u
        if excess <= TOL:
            break
        take = min(q[j] - eta, excess)
        if take > 0:
            q[j] -= take
            excess -= take

    # -- stage 1: strictly improving transfers (highest-u sink, lowest-u source)
    def _l1(qq):
        return float(np.abs(qq - phat).sum())

    for _ in range(2 * n * n + 4):
        if beta - _l1(q) <= 1e-12:
            break
        t = next((tt for tt in up if cap - q[tt] > TOL), None)
        if t is None:
            break
        j = next((jj for jj in dn
                  if jj != t and u[jj] < u[t] - 1e-15 and q[jj] - eta > TOL), None)
        if j is None:
            break
        hi = min(q[j] - eta, cap - q[t])

        def l1_of(m):
            qq = q.copy(); qq[t] += m; qq[j] -= m
            return _l1(qq)

        if l1_of(hi) <= beta + 1e-12:
            m = hi
        else:                       # l1_of is convex in m, l1_of(0) <= beta
            lo_, hi_ = 0.0, hi
            for _ in range(60):
                mid = 0.5 * (lo_ + hi_)
                if l1_of(mid) <= beta:
                    lo_ = mid
                else:
                    hi_ = mid
            m = lo_
        if m <= TOL:
            break
        q[t] += m
        q[j] -= m
    return q


def _project_box_simplex(p, eta):
    """Euclidean projection of p onto {q in Delta : q >= eta} (n*eta <= 1)."""
    n = len(p)
    assert n * eta <= 1 + 1e-12, "n*eta > 1: Mbar is empty"
    # project p - eta onto simplex of mass 1 - n*eta, then add eta
    v = p - eta
    s = 1.0 - n * eta
    if s <= 0:
        return np.full(n, eta)
    w = np.sort(v)[::-1]
    css = np.cumsum(w) - s
    idx = np.arange(1, n + 1)
    cond = w - css / idx > 0
    rho = idx[cond][-1]
    theta = css[rho - 1] / rho
    return np.maximum(v - theta, 0.0) + eta


def extended_sigma(phat, beta, u, delta, eta):
    """max_{Q in C} sigma_delta(Q(.),u) and the attaining row."""
    q = optimistic_row(phat, beta, u, eta)
    d = kl_dual(q, u, delta)
    return d["sigma"], q, d


# --------------------------------------------------------------------------
# 3.  Value iteration (span-based, relative)
# --------------------------------------------------------------------------

def _span(x):
    return float(x.max() - x.min())


def robust_evi(phat, beta, r, delta, eta, h0=None, tol=1e-9, max_iter=20000):
    """Fixed point of L_k u(s) = max_a max_{Q in C_k} { r(s,a) + sigma^Q_{s,a}(u) }."""
    S, A = r.shape
    h = np.zeros(S) if h0 is None else h0.copy()
    for it in range(max_iter):
        new = np.empty(S)
        greedy = np.empty(S, dtype=int)
        for s in range(S):
            vals = np.empty(A)
            for a in range(A):
                sg, _, _ = extended_sigma(phat[s, a], beta[s, a], h, delta, eta)
                vals[a] = r[s, a] + sg
            greedy[s] = int(np.argmax(vals))
            new[s] = vals[greedy[s]]
        d = new - h
        if _span(d) < tol:
            g = 0.5 * (d.max() + d.min())
            return g, new - new[0], greedy, it
        h = new - new[0]
    g = 0.5 * (d.max() + d.min())
    return g, h, greedy, max_iter


def robust_vi_nominal(P, r, delta, h0=None, tol=1e-10, max_iter=50000):
    """Fixed point of L_P^rob: optimal robust gain/bias under the true kernel."""
    S, A = r.shape
    h = np.zeros(S) if h0 is None else h0.copy()
    for it in range(max_iter):
        new = np.empty(S)
        pi = np.empty(S, dtype=int)
        for s in range(S):
            vals = np.array([r[s, a] + sigma_delta(P[s, a], h, delta) for a in range(A)])
            pi[s] = int(np.argmax(vals))
            new[s] = vals[pi[s]]
        d = new - h
        if _span(d) < tol:
            return 0.5 * (d.max() + d.min()), new - new[0], pi
        h = new - new[0]
    return 0.5 * (d.max() + d.min()), h, pi


def robust_policy_eval(P, r, pi, delta, tol=1e-10, max_iter=50000):
    """Fixed point of L_{P,pi}^rob:  g_rob^pi(P) = min_{Q in U^P} g_Q^pi."""
    S = len(pi)
    h = np.zeros(S)
    for it in range(max_iter):
        new = np.array([r[s, pi[s]] + sigma_delta(P[s, pi[s]], h, delta) for s in range(S)])
        d = new - h
        if _span(d) < tol:
            return 0.5 * (d.max() + d.min()), new - new[0]
        h = new - new[0]
    return 0.5 * (d.max() + d.min()), h


# ---- nominal (non-robust) counterparts, for the baseline -----------------

def nominal_evi(phat, beta, r, h0=None, tol=1e-9, max_iter=20000):
    """UCRL2-style extended value iteration (no KL ball)."""
    S, A = r.shape
    h = np.zeros(S) if h0 is None else h0.copy()
    for it in range(max_iter):
        new = np.empty(S)
        greedy = np.empty(S, dtype=int)
        for s in range(S):
            vals = np.empty(A)
            for a in range(A):
                q = optimistic_row(phat[s, a], beta[s, a], h, 0.0)
                vals[a] = r[s, a] + q @ h
            greedy[s] = int(np.argmax(vals))
            new[s] = vals[greedy[s]]
        d = new - h
        if _span(d) < tol:
            return 0.5 * (d.max() + d.min()), new - new[0], greedy, it
        h = new - new[0]
    return 0.5 * (d.max() + d.min()), h, greedy, max_iter


def nominal_gain(P, r, pi):
    """Exact average reward of pi under kernel P (unichain)."""
    S = len(pi)
    M = np.array([P[s, pi[s]] for s in range(S)])
    # stationary distribution
    A = np.vstack([M.T - np.eye(S), np.ones(S)])
    b = np.zeros(S + 1); b[-1] = 1.0
    nu = np.linalg.lstsq(A, b, rcond=None)[0]
    return float(nu @ np.array([r[s, pi[s]] for s in range(S)])), nu


def nominal_opt(P, r, tol=1e-11, max_iter=50000):
    S, A = r.shape
    h = np.zeros(S)
    for it in range(max_iter):
        new = np.empty(S); pi = np.empty(S, dtype=int)
        for s in range(S):
            vals = np.array([r[s, a] + P[s, a] @ h for a in range(A)])
            pi[s] = int(np.argmax(vals)); new[s] = vals[pi[s]]
        d = new - h
        if _span(d) < tol:
            return 0.5 * (d.max() + d.min()), new - new[0], pi
        h = new - new[0]
    return 0.5 * (d.max() + d.min()), h, pi


# --------------------------------------------------------------------------
# 4.  Confidence radius (Lemma "kernel-concentration")
# --------------------------------------------------------------------------

def beta_prime(N, k, S, A, alpha):
    return 2.0 * np.sqrt((S + np.log(S * A / alpha) + 2 * k) / np.maximum(1.0, N))


# --------------------------------------------------------------------------
# 5.  Environments
# --------------------------------------------------------------------------

def make_env(P, r):
    return dict(P=np.asarray(P, float), r=np.asarray(r, float),
                S=len(r), A=r.shape[1],
                eta=float(np.asarray(P, float).min()))


def check_assumption(env, delta):
    """Assumption 1: eta_P >= sqrt(8 delta);  also needs |S| eta_P <= 1."""
    eta = env["eta"]
    return dict(eta_P=eta, sqrt8delta=np.sqrt(8 * delta),
                holds=eta >= np.sqrt(8 * delta) - 1e-12,
                S_eta=env["S"] * eta,
                H_delta=1.0 / (env["S"] * np.sqrt(2 * delta)),
                contraction=1.0 - env["S"] * np.sqrt(2 * delta))


def L_delta_const(S, delta):
    H = 1.0 / (S * np.sqrt(2 * delta))
    return H / np.sqrt(8 * delta) * (1.0 / np.sqrt(delta) + 4.0 / 3.0)


# --------------------------------------------------------------------------
# 6.  Relaxed-support (Extensions) versions
# --------------------------------------------------------------------------

def optimistic_row_supp(phat, beta, u, lo, supp):
    """optimistic_row restricted to a known support, with q >= lo on it."""
    idx = np.flatnonzero(supp)
    sub = optimistic_row(phat[idx], beta, u[idx], lo)
    q = np.zeros_like(phat, dtype=float)
    q[idx] = sub
    return q


def robust_policy_evi(phat, beta, r, pi, delta, lo, supp,
                      h0=None, tol=1e-10, max_iter=50000):
    """Fixed point of L_{k,pi} u(s) = max_{Q in C_k} { r(s,pi(s)) + sigma^Q_{s,pi(s)}(u) }."""
    S = len(pi)
    h = np.zeros(S) if h0 is None else h0.copy()
    for it in range(max_iter):
        new = np.empty(S)
        for s in range(S):
            a = int(pi[s])
            q = optimistic_row_supp(phat[s, a], beta[s, a], h, lo, supp[s, a])
            new[s] = r[s, a] + kl_dual(q, h, delta)["sigma"]
        d = new - h
        if _span(d) < tol:
            return 0.5 * (d.max() + d.min()), new - new[0]
        h = new - new[0]
    return 0.5 * (d.max() + d.min()), h


def extended_sigma_supp(phat, beta, u, delta, lo, supp):
    """Support-restricted optimism: max_{Q in C_k cap Mbar_and} sigma^Q(u).
    Optimistic mass stays on the known support; KL adversary acts on that support."""
    q = optimistic_row_supp(phat, beta, u, lo, supp)
    d = kl_dual(q, u, delta)
    return d["sigma"], q, d


def robust_evi_supp(phat, beta, r, delta, lo, supp, h0=None, tol=1e-9, max_iter=50000):
    """Extensions (Algorithm 2) policy selection by robust extended value iteration.

    Fixed point of  L_k u(s) = max_a max_{Q in C_k cap Mbar_and} { r(s,a) + sigma^Q_{s,a}(u) }.
    Same span-based relative VI as robust_evi, but the optimistic row is restricted
    to the known support with floor `lo = sqrt(eps*delta)` instead of a full-support
    floor. Greedy policy at the fixed point == argmax_pi gbar_k^pi (no enumeration)."""
    S, A = r.shape
    h = np.zeros(S) if h0 is None else h0.copy()
    for it in range(max_iter):
        new = np.empty(S)
        greedy = np.empty(S, dtype=int)
        for s in range(S):
            vals = np.empty(A)
            for a in range(A):
                sg, _, _ = extended_sigma_supp(phat[s, a], beta[s, a], h,
                                               delta, lo, supp[s, a])
                vals[a] = r[s, a] + sg
            greedy[s] = int(np.argmax(vals))
            new[s] = vals[greedy[s]]
        d = new - h
        if _span(d) < tol:
            return 0.5 * (d.max() + d.min()), new - new[0], greedy, it
        h = new - new[0]
    return 0.5 * (d.max() + d.min()), h, greedy, max_iter


# --------------------------------------------------------------------------
# 7.  Assumption 2 quantities: Doeblin constants and the competing bounds
# --------------------------------------------------------------------------

def doeblin_constants(P, m_max=64):
    """Smallest m with min_pi min_{s,s'} P_pi^m(s,s') > 0, and the constant p
    against the uniform reference psi = 1/|S|.

    min_pi P_pi^m(s,s') over STATIONARY pi couples the steps, so we minimise over
    the larger class of history-dependent policies via the min-product DP

        g_1(s,s')   = min_a P(s'|s,a)
        g_{m+1}(s,s') = min_a sum_u P(u|s,a) g_m(u,s')

    which lower-bounds the stationary min. Conservative in the right direction:
    any (m,p) it certifies is genuinely satisfied. Returns (m_and, p_and, frak_p).
    """
    S, A, _ = P.shape
    g = P.min(axis=1)                       # g_1(s,s') = min_a P(s'|s,a)
    for m in range(1, m_max + 1):
        lo = g.min()
        if lo > 0:
            # P^m(s,s') >= lo = p * psi(s') = p/|S|  =>  p = |S| * lo
            return m, float(S * lo), float(P[P > 0].min())
        # g_{m+1}(s,s') = min_a sum_u P(u|s,a) g_m(u,s')
        #   P[s,a] @ g  ->  sum_u P(u|s,a) g_m(u,.)   (shape |S|)
        g = np.stack([np.stack([P[s, a] @ g for a in range(A)]).min(axis=0)
                      for s in range(S)])
    return None, 0.0, float(P[P > 0].min())


def L_delta_and(m_and, p_and, delta, eps):
    """Corollary cor:relaxed-lipschitz:
        L_{delta,and} = (m_and / p_rob) * (1/(2 sqrt(delta)) + 2/3) / sqrt(eps*delta)
    with p_rob = p_and * (sqrt(delta)(sqrt(eps) - sqrt(2)))^{m_and}."""
    p_rob = p_and * (np.sqrt(delta) * (np.sqrt(eps) - np.sqrt(2))) ** m_and
    if p_rob <= 0:
        return np.inf, 0.0
    L = (m_and / p_rob) * (1.0 / (2 * np.sqrt(delta)) + 2.0 / 3.0) / np.sqrt(eps * delta)
    return float(L), float(p_rob)


def chi2(q, p):
    """chi^2(q || p) = sum_x (q(x)-p(x))^2 / p(x).
    Lemma lem:chi-square-robust-backup-sensitivity assumes supp(p)=supp(q); if q
    puts mass where p does not, chi^2 is +inf and the bound is vacuous."""
    if np.any((q > 0) & (p <= 0)):
        return float("inf")
    m = p > 0
    return float((((q[m] - p[m]) ** 2) / p[m]).sum())


def backup_bounds(q, p, u, delta, eps, beta=None, m_and=None, p_and=None):
    """Every bound the paper states on the SAME object, the operator gap
        gap := sigma_delta(q,u) - sigma_delta(p,u),
    so they can be compared directly against the truth.

    returns dict with
      gap          actual
      l1_kappa     ||q-p||_1 * kappa_loc(q,u,delta)      (Lem. local-robust-backup-confidence-error)
      chi2_var     lambda*_q sqrt(V_p(ell*_q) chi^2(q||p)) (Lem. chi-square-robust-backup-sensitivity)
      kappa_var    kappa_loc bounded by its variance form  (appendix)
      kappa_span   kappa_loc bounded by its span form      (Prop. uniform-kappa-bound)
      unif_L       2 beta * L_{delta,and}                  (Cor. relaxed-lipschitz)
    """
    dq = kl_dual(q, u, delta)
    dp = kl_dual(p, u, delta)
    gap = dq["sigma"] - dp["sigma"]

    kap = dq["kappa"]
    l1 = float(np.abs(q - p).sum())
    out = dict(gap=float(gap), l1=l1, kappa_loc=float(kap),
               l1_kappa=float(l1 * kap), lam_star=float(dq["lam"]))

    # chi^2 / variance-aware route
    m = q > 0
    ell = np.zeros_like(q)
    ell[m] = dq["p"][m] / q[m]
    mp = float(p[m] @ ell[m])
    V_p_ell = float((p[m] * (ell[m] - mp) ** 2).sum())
    c2 = chi2(q, p)
    out.update(V_p_ell=V_p_ell, chi2=float(c2),
               chi2_var=float(dq["lam"] * np.sqrt(max(V_p_ell, 0.0) * c2)))

    # the two ways the paper bounds kappa_loc itself
    sp = float(_span(u))
    Vq = float((q * (u - q @ u) ** 2).sum())
    out["kappa_var"] = float((np.sqrt(Vq / delta) + (2. / 3.) * sp) / np.sqrt(eps * delta))
    out["kappa_span"] = float(sp * (1. / (2 * np.sqrt(delta)) + 2. / 3.) / np.sqrt(eps * delta))

    if beta is not None and m_and is not None and p_and is not None:
        L, p_rob = L_delta_and(m_and, p_and, delta, eps)
        out["unif_L"] = float(2 * beta * L)
        out["L_delta_and"] = L
        out["p_rob"] = p_rob
    return out


def worst_case_stationary(P, r, pi, delta, tol=1e-11, max_iter=50000):
    """Robust policy evaluation that also returns nu, the stationary distribution
    of a worst-case kernel attaining g^pi_rob(P).

    The inner minimiser of sigma_delta(p_{s,pi(s)}, h) at the fixed point IS the
    adversary's kernel row, so we read it off kl_dual and take its stationary law.
    Returns (g, h, nu, Qstar).
    """
    S = len(pi)
    h = np.zeros(S)
    for _ in range(max_iter):
        new = np.empty(S)
        for s in range(S):
            a = int(pi[s])
            new[s] = r[s, a] + kl_dual(P[s, a], h, delta)["sigma"]
        d = new - h
        if _span(d) < tol:
            g = 0.5 * (d.max() + d.min())
            h = new - new[0]
            break
        h = new - new[0]
    else:
        g = 0.5 * (d.max() + d.min())
    Q = np.stack([kl_dual(P[s, int(pi[s])], h, delta)["p"] for s in range(S)])
    # stationary distribution of Q (power iteration; Q is Doeblin => unique)
    nu = np.full(S, 1.0 / S)
    for _ in range(20000):
        nxt = nu @ Q
        if np.abs(nxt - nu).sum() < 1e-13:
            nu = nxt
            break
        nu = nxt
    nu = np.maximum(nu, 0.0)
    nu = nu / nu.sum()
    return float(g), h, nu, Q
