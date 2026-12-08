"""Unit plan (lavr_run.py --plan orr_plan) of ODE 终点加噪救回的端到端检验: FK + DAS, K = 64, classes 1 and 3.

Unit names and seed keys of lavr_plan, so every config pairs with base, the particle-count curve (smc-lookahead-vr
seeds 0-2, smc-reuse-rescue seeds 3-5) and resc0.5 (smc-reuse-rescue seeds 0-5) at the same seed.
  repro    resc0.5, class 1, seed 0: must reproduce the smc-reuse-rescue unit of the same name bit for bit (the
           rescue events, the main loop through LASampler.main_eval and wave1.Model.eval).
  methods  METHODS (orr.py) at seeds 0-5.
Order: repro, every method at class 3 seed 0 (smoke, all new code paths), then the remaining units seed-major.
"""
from lavr_plan import GROUPS, N_STEPS, seed_key, select_stage2, select_stage3, unit  # noqa: F401

STAGED = False
REPRO = 's1_das_c1_K64_resc0.5_s0'
K = 64
CLASSES = (1, 3)
METHODS = ('ode-k_m8o8n16', 'ode-k_m4f13n16', 'ode-k_m8o8n16+r0.5', 'ode-a_m8o8n16', 'skip0.5', 'ch-k_N23',
           'ch-a_N23')
SEEDS = range(6)


def units(root):
    out = [unit(1, 'das', 1, K, 'resc0.5', 0)]
    out += [unit(1, 'das', 3, K, cfg, 0) for cfg in METHODS]
    out += [unit(1, 'das', c, K, cfg, s) for s in SEEDS for c in CLASSES for cfg in METHODS
            if (c, s) != (3, 0)]
    return out


def smoke(us):
    return [u for u in us if u['name'] == REPRO or (u['cls'] == 3 and u['seed'] == 0 and u['cfg'] in METHODS)]


def deps(u, all_units):
    return []


def K_run(u, all_units, root):
    return u['K'], None
