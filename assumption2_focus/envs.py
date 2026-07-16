"""Environment builders. All numeric parameters live in config.py; these are
thin wrappers so callers can pass explicit overrides or use the CONFIG defaults."""
import numpy as np
from config import CONFIG, Assumption1Env, RelaxedEnv, HardInstance


def assumption1_env(cfg: Assumption1Env = None, **overrides):
    cfg = cfg or CONFIG.assumption1
    if overrides:
        cfg = Assumption1Env(**{**cfg.__dict__, **overrides})
    return cfg.build()


def relaxed_env(cfg: RelaxedEnv = None, **overrides):
    cfg = cfg or CONFIG.relaxed
    if overrides:
        cfg = RelaxedEnv(**{**cfg.__dict__, **overrides})
    return cfg.build()


def hard_instance(p=None, rho=None, sign=+1, cfg: HardInstance = None):
    """Backward-compatible: hard_instance(p, rho, sign). If p is omitted, uses
    CONFIG.hard; rho is required (it depends on the horizon)."""
    cfg = cfg or CONFIG.hard
    if p is not None and p != cfg.p:
        cfg = HardInstance(**{**cfg.__dict__, "p": p})
    if rho is None:
        raise ValueError("hard_instance needs rho (horizon-dependent); "
                         "use CONFIG.hard.rho(T)")
    return cfg.build(rho, sign)
