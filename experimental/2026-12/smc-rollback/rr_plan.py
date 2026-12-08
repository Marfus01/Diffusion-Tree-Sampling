"""Unit plan (lavr_run.py --plan rr_plan) of 时间复用与被删节点救回的端到端检验: FK + DAS, K = 64, classes 1 and 3.

Unit names and seed keys of lavr_plan, so every config pairs with base and the particle-count curve of
smc-lookahead-vr at the same seed (common initial noise per (seed, K, class, group)).
  repro    base, class 1, seed 0: must reproduce the smc-lookahead-vr unit of the same name bit for bit.
  methods  METHODS (rr.py) at seeds 0-5.
  curve    base, kp2, kp4, kp8 (stage-1 names) and kp12 (stage-2 name) at seeds 3-5; seeds 0-2 exist in
           smc-lookahead-vr.
Order: repro, every method at seed 0 (all new code paths in the first wave), the long curve units (kp12, kp8), the
remaining methods seed-major, then kp4, kp2, base. smoke(): repro and every method at class 3, seed 0.
"""
from lavr_plan import GROUPS, N_STEPS, seed_key, select_stage2, select_stage3, unit  # noqa: F401

STAGED = False
REPRO = 's1_das_c1_K64_base_s0'
K = 64
CLASSES = (1, 3)
METHODS = ('rr-w_k1', 'rr-u_k1', 'rr-w_k4', 'rr-u_k4', 'resc0.5', 'resc0.8', 'resc0.8cap', 'rr-w+pil_k4')
SEEDS = range(6)
CURVE_SEEDS = (3, 4, 5)


def curve_unit(c, cfg, s):
    return unit(2 if cfg == 'kp12' else 1, 'das', c, K, cfg, s)


def units(root):
    out = [unit(1, 'das', 1, K, 'base', 0)]
    out += [unit(1, 'das', c, K, cfg, 0) for c in CLASSES for cfg in METHODS]
    out += [curve_unit(c, cfg, s) for cfg in ('kp12', 'kp8') for s in CURVE_SEEDS for c in CLASSES]
    out += [unit(1, 'das', c, K, cfg, s) for s in SEEDS[1:] for c in CLASSES for cfg in METHODS]
    out += [curve_unit(c, cfg, s) for cfg in ('kp4', 'kp2', 'base') for s in CURVE_SEEDS for c in CLASSES]
    return out


def smoke(us):
    return [u for u in us if u['name'] == REPRO or (u['cls'] == 3 and u['seed'] == 0 and u['cfg'] in METHODS)]


def deps(u, all_units):
    return []


def K_run(u, all_units, root):
    cfg = u['cfg']
    if cfg.startswith('kp'):
        return int(cfg[2:]) * u['K'], None
    return u['K'], None
