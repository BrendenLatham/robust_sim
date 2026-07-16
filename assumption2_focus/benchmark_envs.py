"""Benchmark and random MDP generators: RiverSwim, SixArms, Garnet.

Every generator returns an env dict (via core.make_env) and works in two regimes:
  regime="assumption1": rows smoothed to full support with floor sqrt(8 delta),
                        so Assumption 1 holds and the uniform-ergodic machinery
                        applies directly.
  regime="relaxed":     positive entries floored at sqrt(eps*delta), zeros kept,
                        for the Extensions (known-support) algorithm.

`smooth_to_floor` mixes a raw kernel with the uniform distribution just enough to
lift every entry to `floor`; this preserves the qualitative dynamics while making
the instance admissible.  Reward matrices are returned in [0,1].
"""
import numpy as np
import core as C


def smooth_to_floor(P, floor):
    """Mix each row with uniform so min entry >= floor. P: (S,A,S)."""
    S = P.shape[-1]
    out = P.copy()
    for s in range(P.shape[0]):
        for a in range(P.shape[1]):
            row = P[s, a]
            # need (1-lam) row + lam/S >= floor for the smallest positive target;
            # for zero entries need lam/S >= floor => lam >= S*floor.
            lam = max(S * floor, 0.0)
            if lam >= 1:
                out[s, a] = np.full(S, 1.0 / S)
            else:
                out[s, a] = (1 - lam) * row + lam / S
    return out


def floor_support(P, floor):
    """Guarantee every positive entry is >= `floor`, exactly, keeping the support.

    The previous version floored then RENORMALISED, which pushes entries back
    below `floor` (at branching 8 this failed on 100% of rows). Instead mix each
    row with the uniform distribution ON ITS OWN SUPPORT:

        row_new = (1 - lam) * row + lam * 1_supp/|supp|,    lam = floor * |supp|

    Both terms are probability vectors on the same support, so row_new is already
    normalised -- no renormalisation, no slippage -- and every positive entry is
    >= lam/|supp| = floor exactly. Requires floor <= 1/|supp|; rows that cannot
    meet it raise, since silently returning an inadmissible kernel is what caused
    the S=30 failures.
    """
    out = P.copy()
    for s in range(P.shape[0]):
        for a in range(P.shape[1]):
            row = P[s, a].copy()
            pos = row > 0
            b = int(pos.sum())
            if b <= 1:
                continue                      # point mass: nothing to floor
            lam = floor * b
            if lam > 1.0 + 1e-12:
                raise ValueError(
                    f"floor {floor:.4f} unreachable at ({s},{a}): support size "
                    f"{b} needs floor <= {1.0/b:.4f} (floor*|supp| = {lam:.3f} > 1)")
            unif = np.zeros_like(row)
            unif[pos] = 1.0 / b
            out[s, a] = (1 - lam) * row + lam * unif
    return out


def max_floor(P):
    """Largest floor achievable on every multi-support row: min_row 1/|supp|."""
    b = (P > 0).sum(axis=-1)
    b = b[b > 1]
    return 1.0 if b.size == 0 else float(1.0 / b.max())


def _finalize(P, r, regime, delta, eps, p_and=0.10):
    if regime == "assumption1":
        P = smooth_to_floor(P, np.sqrt(8 * delta))
    elif regime == "relaxed":
        # Assumption 2. p_and is the CHOSEN floor on positive entries. It cannot
        # exceed 1/max|supp|, so clamp it per instance (with headroom) rather than
        # emitting a kernel that violates the assumption.
        cap = 0.95 * max_floor(P)
        p_and = min(p_and, cap)
        P = floor_support(P, p_and)
        # frak_p_and := min positive transition prob (the paper's \mathfrak{p}_\land).
        # Assumption 2 needs delta <= frak_p^2/eps with eps > 2.
        frak_p = float(P[P > 0].min())
        delta = frak_p ** 2 / eps
    else:
        raise ValueError(regime)
    env = C.make_env(P, r)
    env["p_min"] = float(P[P > 0].min())
    env["regime"] = regime
    env["delta_used"] = float(delta)
    if regime == "relaxed":
        env["frak_p_and"] = float(P[P > 0].min())
        env["p_and_used"] = float(p_and)
        env["eps_eff"] = float(env["frak_p_and"] ** 2 / delta)
    return env


# ---------------------------------------------------------------------------
# RiverSwim (Strehl & Littman).  Chain of n states; action 0 ("left") drifts
# toward state 0, action 1 ("right") pushes toward n-1 but usually slips.
# Small reward at the left end for giving up, large reward at the right end.
# ---------------------------------------------------------------------------
def riverswim(n=6, p_forward=0.6, p_stay=0.35, r_left=0.005, r_right=1.0,
              regime="assumption1", delta=0.005, eps=2.5, p_and=0.10, **_):
    S, A = n, 2
    P = np.zeros((S, A, S))
    p_back = 1.0 - p_forward - p_stay
    for s in range(S):
        # action 0: swim left (deterministic toward 0)
        P[s, 0, max(s - 1, 0)] = 1.0
        # action 1: swim right (stochastic)
        if s == 0:
            P[s, 1, 0] += p_stay + p_back
            P[s, 1, 1] += p_forward
        elif s == S - 1:
            P[s, 1, S - 1] += p_forward + p_stay
            P[s, 1, S - 2] += p_back
        else:
            P[s, 1, s + 1] += p_forward
            P[s, 1, s] += p_stay
            P[s, 1, s - 1] += p_back
    r = np.zeros((S, A))
    r[0, 0] = r_left            # reward for swimming left at the source
    r[S - 1, 1] = r_right       # reward for reaching & pushing at the far bank
    return _finalize(P, r, regime, delta, eps, p_and)


# ---------------------------------------------------------------------------
# SixArms (Strehl & Littman).  Center state 0 with A arms.  From the center,
# action i moves to arm-state i with prob p_i (else stay).  In arm-state i,
# action i pays reward_i and self-loops; any other action returns to center.
# Harder arms are reached less often but pay more.
# ---------------------------------------------------------------------------
def sixarms(n_arms=6, regime="assumption1", delta=0.005, eps=2.5,
            reach=None, payoff=None, p_and=0.10, **_):
    if reach is None:
        reach = np.linspace(1.0, 1.0 / n_arms, n_arms)      # arm 0 easy ... last hard
    if payoff is None:
        payoff = np.linspace(1.0 / n_arms, 1.0, n_arms)     # ... but pays more
    S, A = n_arms + 1, n_arms
    P = np.zeros((S, A, S))
    r = np.zeros((S, A))
    for a in range(A):                       # from center
        P[0, a, a + 1] = reach[a]
        P[0, a, 0] += 1.0 - reach[a]
    for i in range(n_arms):                  # arm-state i+1
        s = i + 1
        for a in range(A):
            if a == i:
                P[s, a, s] = 1.0             # pull the matching arm: stay
                r[s, a] = payoff[i]
            else:
                P[s, a, 0] = 1.0             # wrong action: back to center
    return _finalize(P, r, regime, delta, eps, p_and)


# ---------------------------------------------------------------------------
# Garnet(S, A, b): b reachable successors per (s,a), Dirichlet probs, sparse
# random rewards.  In assumption1 regime b is forced to S (full support).
# ---------------------------------------------------------------------------
def garnet(S=8, A=3, b=None, instance_seed=0, r_sparsity=0.4,
           regime="assumption1", delta=0.005, eps=2.5, dirichlet_alpha=1.0,
           p_and=0.10, **_):
    rng = np.random.default_rng(instance_seed)
    if regime == "assumption1":
        b = S                                 # full support required
    else:
        b = b or max(2, S // 2)
    P = np.zeros((S, A, S))
    for s in range(S):
        for a in range(A):
            succ = rng.choice(S, size=min(b, S), replace=False)
            P[s, a, succ] = rng.dirichlet(np.full(len(succ), dirichlet_alpha))
    r = np.zeros((S, A))
    mask = rng.random((S, A)) < r_sparsity
    r[mask] = rng.uniform(0, 1, mask.sum())
    return _finalize(P, r, regime, delta, eps, p_and)


REGISTRY = {
    "riverswim": riverswim,
    "sixarms": sixarms,
    "garnet": garnet,
}


def build(family, **params):
    """Instantiate any family by name + params. All Assumption-2 aware."""
    if family in REGISTRY:
        return REGISTRY[family](**params)
    import envs
    from config import CONFIG
    if family == "assumption1":
        return envs.assumption1_env()
    if family == "relaxed":
        eps = params.get("eps", CONFIG.relaxed.eps)
        e = envs.relaxed_env()
        frak_p = float(e["P"][e["P"] > 0].min())
        delta = frak_p ** 2 / eps          # Assumption 2: delta = frak_p^2/eps
        e["regime"] = "relaxed"
        e["delta_used"] = float(delta)
        e["frak_p_and"] = frak_p
        e["p_and_used"] = frak_p
        e["eps_eff"] = float(frak_p ** 2 / delta)
        return e
    if family == "hard":
        # Thm 13 instantiation with m_and = 2 (chains empty, frak_m = 0).
        frak_p = params.get("p", CONFIG.hard.p)
        eps = params.get("eps", CONFIG.hard.eps)
        rho = params.get("rho")
        if rho is None:
            rho = np.sqrt(frak_p) / (4 * np.sqrt(params.get("T", 10000)))
        e = envs.hard_instance(p=frak_p, rho=rho, sign=params.get("sign", +1))
        delta = frak_p ** 2 / eps
        e["regime"] = "relaxed"
        e["delta_used"] = float(delta)
        e["frak_p_and"] = float(e["P"][e["P"] > 0].min())
        e["p_and_used"] = float(frak_p)
        e["eps_eff"] = float(e["frak_p_and"] ** 2 / delta)
        return e
    raise ValueError(f"unknown family {family}")
