"""
config.py -- the single control surface for the whole simulation suite.

Nothing numeric is hard-coded anywhere else.  Every environment parameter,
horizon, seed count, grid, and plot setting lives here.  Edit this file (or
construct a CONFIG object programmatically) and re-run any experiment; they all
read from `CONFIG` below.

Structure:
    CONFIG.assumption1   parameters of the Assumption-1 test MDP
    CONFIG.relaxed       parameters of the relaxed-support test MDP
    CONFIG.hard          parameters of the Thm-13 hard-instance family
    CONFIG.algo          algorithm / rollout knobs (reward model, logging, alpha)
    CONFIG.regret        exp_regret.py settings
    CONFIG.shift         exp_shift.py settings
    CONFIG.kappa         exp_kappa.py settings
    CONFIG.plot          shared figure settings
    CONFIG.paths         output filenames

To override a single value at run time without editing the file:
    from config import CONFIG
    CONFIG.regret.b_horizon = 100_000
    CONFIG.hard.p = 0.05
Every script calls `CONFIG.validate()` on load, which enforces the paper's
admissibility conditions (e.g. delta <= eta_P^2/8 for Assumption 1,
delta <= p^2/eps for the relaxed / hard regimes) and fails loudly otherwise.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


# ---------------------------------------------------------------------------
#  Environments
# ---------------------------------------------------------------------------
@dataclass
class Assumption1Env:
    """3-state instance satisfying Assumption 1 (eta_P >= sqrt(8 delta)).

    States: 0 = decision, 1 = good (r=1), 2 = bad (r=0).
    `base_good` is P(good | 0, a1); action a2 shifts `branch` mass from good to
    bad in exchange for immediate reward `r_decision_a2` at the decision state.
    """
    eta: float = 0.20                 # floor mass on every coordinate of row 0
    base_good: float = 0.60           # P(good | 0, a1)
    branch: float = 0.24              # mass a2 moves good->bad  (was `c`)
    r_decision_a2: float = 0.905      # r(0, a2); a1 reward fixed at 0.50 below
    r_decision_a1: float = 0.50
    good_self: float = 0.60           # P(good | good), symmetric bad_self
    delta: float = 0.005              # robustness radius for this instance

    def build(self):
        import core as C
        e, bg, c = self.eta, self.base_good, self.branch
        P = np.zeros((3, 2, 3))
        P[0, 0] = [e, bg, 1 - e - bg]
        P[0, 1] = [e, bg - c, 1 - e - bg + c]
        P[1, 0] = P[1, 1] = [e, self.good_self, 1 - e - self.good_self]
        P[2, 0] = P[2, 1] = [e, 1 - e - self.good_self, self.good_self]
        r = np.array([[self.r_decision_a1, self.r_decision_a2],
                      [1.0, 1.0], [0.0, 0.0]])
        return C.make_env(P, r)


@dataclass
class RelaxedEnv:
    """4-state relaxed-support instance (P(0|0,a)=0 so eta_P=0).

    States: 0 = decision, 1 = M (safe), 2 = G (r=1), 3 = B (r=0).
    action 0 = safe (mass on M), action 1 = risky (mass split G/B).
    """
    pm: float = 0.20                  # minimum positive transition prob (p_and)
    rM: float = 0.49                  # reward at the safe state M
    delta: float = 0.015              # robustness radius (needs <= pm^2/eps)
    eps: float = 2.6666666666666665   # slack constant, > 2  (pm^2/delta here)

    def build(self):
        import core as C
        pm = self.pm
        P = np.zeros((4, 2, 4))
        P[0, 0] = [0.0, 1 - 2 * pm, pm, pm]
        P[0, 1] = [0.0, pm, (1 - pm) / 2, (1 - pm) / 2]
        for s in (1, 2, 3):
            P[s, 0] = P[s, 1] = [2 * pm, (1 - 2 * pm) / 3,
                                 (1 - 2 * pm) / 3, (1 - 2 * pm) / 3]
        r = np.array([[0.0, 0.0], [self.rM, self.rM], [1.0, 1.0], [0.0, 0.0]])
        env = C.make_env(P, r)
        env["p_min"] = float(P[P > 0].min())
        return env


@dataclass
class HardInstance:
    """Thm-13 hard-instance family (m_and = 2, chains empty, states 0,+,-)."""
    p: float = 0.08                   # p_and, the min positive transition prob
    eps: float = 2.5                  # slack constant > 2; delta = p^2/eps
    r_plus: float = 1.0
    r_minus: float = 0.0
    r_decision: float = 0.5

    @property
    def delta(self) -> float:
        return self.p ** 2 / self.eps

    @property
    def lo(self) -> float:
        """sqrt(eps*delta): the support floor for C_k in the relaxed algorithm."""
        return np.sqrt(self.eps * self.delta)

    def rho(self, T: int) -> float:
        """rho_T = sqrt(p)/(4 sqrt(T)), the KL-indistinguishable perturbation."""
        return np.sqrt(self.p) / (4 * np.sqrt(T))

    def w0(self) -> float:
        """omega_0 stationary-mass constant with m_frak = 0 (m_and = 2)."""
        sq = np.sqrt(self.delta / 2)
        return 1.0 / (1.0 + (4 * self.p + sq) / (self.p - sq))

    def build(self, rho: float, sign: int = +1):
        import core as C
        p = self.p
        e0, ep, em = np.eye(3)
        qp = (1 - 4 * p) * e0 + (2 * p + rho) * ep + (2 * p - rho) * em
        qm = (1 - 4 * p) * e0 + (2 * p - rho) * ep + (2 * p + rho) * em
        zp = p * e0 + (1 - p) * ep
        zm = p * e0 + (1 - p) * em
        P = np.zeros((3, 2, 3))
        P[0, 0], P[0, 1] = (qp, qm) if sign > 0 else (qm, qp)
        P[1, 0] = P[1, 1] = zp
        P[2, 0] = P[2, 1] = zm
        r = np.array([[self.r_decision, self.r_decision],
                      [self.r_plus, self.r_plus], [self.r_minus, self.r_minus]])
        return C.make_env(P, r)


# ---------------------------------------------------------------------------
#  Algorithm / rollout
# ---------------------------------------------------------------------------
@dataclass
class AlgoCfg:
    reward_model: str = "bernoulli"   # "bernoulli" (mean r) or "deterministic"
    record_every: int = 200           # log the trajectory every this many steps
    alpha: float | None = None        # confidence level; None => 1/T
    s0: int = 0                       # initial state
    evi_tol: float = 1e-9             # span-VI stopping tolerance
    evi_max_iter: int = 50000


# ---------------------------------------------------------------------------
#  Experiments
# ---------------------------------------------------------------------------
@dataclass
class RegretCfg:
    b_horizon: int = 300_000          # horizon for the B(T) panels (a,b)
    b_seeds: int = 8                  # seeds averaged for B(T)
    hard_horizons: list = field(
        default_factory=lambda: [2000, 5000, 10000, 20000, 40000, 80000])
    hard_seeds: int = 12              # seeds per horizon for the hard panel
    kappa_grid: int = 21              # #theta samples for kappa_rho inf over ball


@dataclass
class ShiftCfg:
    t_online: int = 20_000            # online horizon for the deployed mixtures
    seeds: int = 5
    grid_points: int = 25             # #deployment radii on the x-axis
    grid_max_mult: float = 2.0        # x-axis runs 0 .. grid_max_mult * training delta
    run_online_curves: bool = True    # also plot Alg.1 / UCRL2 online mixtures


@dataclass
class KappaCfg:
    eta_exp_lo: float = -9.0          # eta grid = logspace(lo, hi, n)
    eta_exp_hi: float = -1.1
    eta_points: int = 60
    deltas: list = field(default_factory=lambda: [0.01, 0.05, 0.10])
    # K3 (Lemma 22) scan
    k3_delta_lo_exp: float = -5.0
    k3_delta_hi_exp: float = -2.2
    k3_delta_points: int = 20
    k3_eta_points: int = 12
    # K4 (L_delta looseness) scan
    k4_S: int = 3
    k4_deltas: list = field(default_factory=lambda: [0.001, 0.002, 0.005, 0.01])
    k4_samples: int = 4000
    # K6 (Lemma 24) scan
    k6_p: list = field(default_factory=lambda: [0.02, 0.05, 0.08, 0.12])
    k6_eps: list = field(default_factory=lambda: [2.5, 4.0, 8.0])
    k6_T: list = field(default_factory=lambda: [1e4, 1e5, 1e6])


# ---------------------------------------------------------------------------
#  Presentation / output
# ---------------------------------------------------------------------------
@dataclass
class SweepCfg:
    """The Assumption-2 data-generating run.

    A 'job' = one (instance, algo, traj_seed, horizon). The driver takes the
    Cartesian product, skips inadmissible combos (recording why), runs each job
    independently and resume-safely.

    ASSUMPTION 2 = P is (m,p)-Doeblin with reference psi(.) > 0, and
    delta <= frak_p_and^2 / eps with eps > 2, where
    frak_p_and := min positive transition probability.

    Two hard constraints are enforced in jobgrid.py, both learned the hard way:

    (1) DOEBLIN THRESHOLD. psi(.) > 0 demands every state reachable from every
        state in EXACTLY m steps under EVERY policy. For random supports this
        needs the per-state intersection of the |A| action supports to be
        nonempty, i.e. roughly  |A|(|S| - b) < |S|,  i.e.  b > |S|(|A|-1)/|A|.
        Measured: b = b_min-1 -> 0% Doeblin; b_min -> 50-92%; b_min+1 -> 100%.
        Garnet branching is therefore swept RELATIVE to
            b_min := ceil(|S|(|A|-1)/|A|).
        Every instance's (m_and, p_and) is computed and non-Doeblin draws are
        dropped, not silently kept.

    (2) FLOOR REACHABILITY. The support floor cannot exceed 1/max|supp|;
        benchmark_envs clamps p_and per instance and derives
        delta = frak_p_and^2 / eps, so eps_eff == eps by construction.
    """
    out_dir: str = "data"
    n_workers: int = 0                 # 0 => os.cpu_count()
    n_checkpoints: int = 200           # log-spaced trajectory checkpoints per job

    # --- scope -----------------------------------------------------------
    # Assumption 2 is the paper's main regime; Assumption 1 is scaffolding, and
    # its kernels are sqrt(delta/delta_max)-uniform by construction, hence empty.
    # We keep ONE Assumption-1 constructed instance for the record and no more.
    regimes: list = field(default_factory=lambda: ["relaxed"])
    families: list = field(default_factory=lambda: [
        "garnet", "hard", "relaxed", "riverswim", "sixarms"])

    # --- Assumption 2 constants -----------------------------------------
    eps_values: list = field(default_factory=lambda: [2.5, 8.0])
    p_and_target: float = 0.10         # desired support floor (clamped per instance)

    # --- Garnet ensemble -------------------------------------------------
    garnet_S: list = field(default_factory=lambda: [5, 8, 15])
    garnet_A: list = field(default_factory=lambda: [2, 4])
    # branching offsets relative to b_min = ceil(S(A-1)/A); `None` means full
    # support (b = S, which forces m_and = 1).
    garnet_b_offsets: list = field(default_factory=lambda: [0, 1, None])
    n_instances: int = 20              # random instances per (S, A, b, eps)
    dirichlet_alpha: float = 1.0
    r_sparsity: float = 0.4

    # --- benchmarks (kept cheap: the paper STATES their result) ----------
    riverswim_n: list = field(default_factory=lambda: [4, 6, 10, 20])
    sixarms_arms: list = field(default_factory=lambda: [4, 6])

    # --- horizons / seeds / algorithms -----------------------------------
    horizons: list = field(default_factory=lambda: [
        2000, 5000, 10000, 20000, 40000, 80000, 160000])
    traj_seeds: int = 20
    hard_seeds: int = 12
    # Assumption 2 runs BOTH the paper's algorithm and the UCRL2 baseline, so
    # the regret comparison exists. ("relaxed" = support-restricted robust EVI.)
    algos: list = field(default_factory=lambda: ["relaxed", "nominal"])

    # --- Thm 13 hard instance -------------------------------------------
    # Thm 13 fixes an EVEN m_and >= 2 and frak_p_and in (0, 1/8]. m_and = 2 makes
    # the chains empty (frak_m = 0); that is the instantiation implemented.
    hard_p: float = 0.08
    hard_m_and: int = 2

    # --- per-instance extras ---------------------------------------------
    shift_points: int = 25             # deployment radii in [0, shift_mult*delta]
    shift_mult: float = 2.0
    shift_online: bool = True
    log_bound_chain: bool = True       # per-episode kappa/chi^2/L_delta bounds
    max_doeblin_m: int = 16


@dataclass
class PlotCfg:
    dpi: int = 150
    figsize_3panel: tuple = (15.5, 4.3)
    color_robust: str = "C0"
    color_nominal: str = "C3"
    color_reference: str = "k"
    band_alpha: float = 0.2


@dataclass
class Paths:
    fig_regret: str = "fig_regret.png"
    fig_shift: str = "fig_shift.png"
    fig_kappa: str = "fig_kappa.png"
    res_regret: str = "res_regret.json"
    res_shift: str = "res_shift.json"
    res_kappa: str = "res_kappa.json"
    hard_cache: str = "hard.json"


# ---------------------------------------------------------------------------
#  Top-level config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    seed: int = 0
    assumption1: Assumption1Env = field(default_factory=Assumption1Env)
    relaxed: RelaxedEnv = field(default_factory=RelaxedEnv)
    hard: HardInstance = field(default_factory=HardInstance)
    algo: AlgoCfg = field(default_factory=AlgoCfg)
    regret: RegretCfg = field(default_factory=RegretCfg)
    shift: ShiftCfg = field(default_factory=ShiftCfg)
    kappa: KappaCfg = field(default_factory=KappaCfg)
    sweep: SweepCfg = field(default_factory=SweepCfg)
    plot: PlotCfg = field(default_factory=PlotCfg)
    paths: Paths = field(default_factory=Paths)

    def validate(self):
        """Enforce the paper's admissibility conditions; raise on violation."""
        msgs = []
        a = self.assumption1
        eta_row0 = min(a.eta, a.base_good, 1 - a.eta - a.base_good)
        if a.delta > eta_row0 ** 2 / 8 + 1e-15:
            msgs.append(f"Assumption 1 violated: delta={a.delta} > eta_P^2/8 "
                        f"={eta_row0**2/8:.5g} (eta_P={eta_row0:.4g})")
        if not (0 < a.branch <= a.base_good):
            msgs.append(f"assumption1.branch={a.branch} must be in (0, base_good]")
        r = self.relaxed
        if r.delta > r.pm ** 2 / 2 + 1e-15:
            msgs.append(f"relaxed: delta={r.delta} > pm^2/eps needs eps>2; "
                        f"pm^2/2={r.pm**2/2:.5g} is the hard ceiling")
        if r.eps <= 2:
            msgs.append(f"relaxed.eps={r.eps} must be > 2")
        h = self.hard
        if h.eps <= 2:
            msgs.append(f"hard.eps={h.eps} must be > 2")
        if not (0 < h.p <= 1 / 8):
            msgs.append(f"hard.p={h.p} must be in (0, 1/8]")
        if msgs:
            raise ValueError("config.validate() failed:\n  - " + "\n  - ".join(msgs))
        return self


CONFIG = Config()
