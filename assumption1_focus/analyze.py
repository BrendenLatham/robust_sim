"""analyze.py -- DOWNSTREAM plotting, reads only the parquet tables. Never runs a
simulation. This is the 'after the fact' step: every figure is reconstructed from
data/, so the same tables support any other analysis you write.

Usage:  python analyze.py            # -> figures/*.png from data/*.parquet
"""
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import CONFIG

DATA = CONFIG.sweep.out_dir
FIGS = os.path.join(DATA, "figures")
os.makedirs(FIGS, exist_ok=True)


def load(name):
    return pd.read_parquet(os.path.join(DATA, name + ".parquet"))


def fit_slope(x, y):
    m = (x > 0) & (y > 0)
    return np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0] if m.sum() > 1 else np.nan


def fig_regret_rate():
    """Rate verification. The clean sqrt(T) test is the hard instance (Thm 13);
    random/benchmark families have no reversal so their policy-regret slope is not
    diagnostic. We fit the hard family separately and show the ensemble for context."""
    runs, inst = load("runs"), load("instances")
    df = runs.merge(inst[["instance_id", "family", "S"]], on="instance_id")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))

    # (a) hard-instance minimax regret vs T. Each (T, sign) is its own instance
    # with rho=rho(T); the minimax value at T is the max over signs and seeds.
    hard = df[df["family"] == "hard"]
    if len(hard):
        g = hard.groupby("T")["reg_pol_T"].max()
        s = fit_slope(g.index.values.astype(float), g.values)
        ax[0].loglog(g.index, g.values, "C0-o", label=f"hard (slope {s:.2f})")
        ax[0].loglog(g.index, g.values.max() * (g.index / g.index.max()) ** .5,
                     "k--", alpha=.6, label=r"$\sqrt{T}$")
        ax[0].set_xlabel("T"); ax[0].set_ylabel("minimax robust policy regret")
        ax[0].set_title("(a) Hard instance rate (Thm 13)")
        ax[0].legend(fontsize=8); ax[0].grid(alpha=.3, which="both")

    # (b) B(t)/sqrt(t) by family from the timeseries (the always-defined quantity)
    ts = load("timeseries").merge(
        runs[["job_id", "instance_id", "T"]], on="job_id").merge(
        inst[["instance_id", "family"]], on="instance_id")
    ts = ts[ts["T"] == ts["T"].max()]
    for fam, gg in ts.groupby("family"):
        piv = gg.groupby("t")["B_t"].mean()
        ax[1].semilogx(piv.index, piv.values / np.sqrt(piv.index), label=fam)
    ax[1].set_xlabel("t"); ax[1].set_ylabel(r"$B(t)/\sqrt{t}$")
    ax[1].set_title(r"(b) $B(t)/\sqrt{t}$ by family (bounded $\Rightarrow$ rate holds)")
    ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "regret_rate.png"), dpi=140)
    hs = fit_slope(hard.groupby("T")["reg_pol_T"].max().index.values.astype(float),
                   hard.groupby("T")["reg_pol_T"].max().values) if len(hard) else np.nan
    print("regret_rate.png: hard-instance slope", round(float(hs), 3), "(theory 0.5)")


def fig_shift_payoff():
    """Robustness payoff: robust vs nominal worst-case gain across the ensemble."""
    sh, inst = load("shift"), load("instances")
    sh = sh.merge(inst[["instance_id", "family", "delta"]], on="instance_id")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    piv = sh.pivot_table(index=["instance_id", "delta_prime"],
                         columns="policy_source", values="worst_case_gain").reset_index()
    if {"pi_rob_star", "pi_nom_star"}.issubset(piv.columns):
        piv["rel"] = 100 * (piv["pi_rob_star"] - piv["pi_nom_star"]) / \
            piv["pi_nom_star"].abs().clip(lower=1e-9)
        for iid, g in piv.groupby("instance_id"):
            g = g.sort_values("delta_prime")
            ax[0].plot(g["delta_prime"], g["rel"], alpha=.3, color="C0")
        mean = piv.groupby("delta_prime")["rel"].mean()
        ax[0].plot(mean.index, mean.values, "C3", lw=2, label="ensemble mean")
        ax[0].axhline(0, color="k", lw=.8)
        ax[0].set_xlabel(r"deployment radius $\delta'$")
        ax[0].set_ylabel("robust vs nominal gain (%)")
        ax[0].set_title("(a) Robustness payoff across instances")
        ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    # (b) online-deployed policies vs analytic optima at delta'=training delta
    src = sh[np.isclose(sh["delta_prime"], sh["delta"], atol=sh["delta"].max())]
    order = ["pi_nom_star", "ucrl2_online", "alg1_online", "relaxed_online", "pi_rob_star"]
    present = [s for s in order if s in sh["policy_source"].unique()]
    vals = [sh[sh.policy_source == s]["worst_case_gain"].mean() for s in present]
    ax[1].bar(range(len(present)), vals, color="C0")
    ax[1].set_xticks(range(len(present))); ax[1].set_xticklabels(present, rotation=30, fontsize=7)
    ax[1].set_ylabel("mean worst-case gain")
    ax[1].set_title("(b) deployed policies"); ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "shift_payoff.png"), dpi=140)
    print("shift_payoff.png written")


def fig_kappa():
    if not os.path.exists(os.path.join(DATA, "kappa.parquet")):
        print("kappa.parquet absent (run sweep_kappa.py); skipping")
        return
    k = load("kappa")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    k1 = k[k.check == "K1"]
    for delta, g in k1.groupby("delta"):
        g = g.sort_values("eta")
        ax[0].loglog(g["eta"], g["kappa"], label=f"delta={delta}")
        ax[0].loglog(g["eta"], g["pred"], "k--", alpha=.4)
    ax[0].set_xlabel(r"$\eta$"); ax[0].set_ylabel(r"$\kappa_{loc}$")
    ax[0].set_title("(a) K1 divergence; dashed=prediction")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3, which="both")
    k4 = k[k.check == "K4"].sort_values("delta")
    if len(k4):
        ax[1].loglog(k4["delta"], k4["sup_kappa"], "C0-o", label="true sup kappa")
        ax[1].loglog(k4["delta"], k4["L_delta"], "C3-s", label="L_delta")
        ax[1].set_xlabel(r"$\delta$"); ax[1].set_title("(b) K4: L_delta looseness")
        ax[1].legend(fontsize=8); ax[1].grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "kappa.png"), dpi=140)
    print("kappa.png written")


if __name__ == "__main__":
    fig_regret_rate()
    fig_shift_payoff()
    fig_kappa()
    print("figures ->", FIGS)
