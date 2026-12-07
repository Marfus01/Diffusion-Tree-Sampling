"""Unit plan (lavr_run.py --plan lavr_oracle) of the ranking upper bound (排序上界的端到端检验): same K, NFE not matched.

Cells: groups fk, das x classes 1, 3 x K in (16, 64), with the stage-1 unit names and seed keys of lavr_plan, so
the oracle units pair with base and defplug0.3 of smc-lookahead-vr at the same seeds (0-2 exist there).
  repro   base, fk, class 1, K = 16, seed 0: must reproduce the smc-lookahead-vr unit of the same name.
  oracle  ORACLE_CFGS at ORACLE_SEEDS, FK-SMC first (about 6 times the NFE of FK + DAS per unit), seed-major.
Sizing (oracle_probe, n = 32): about 345 (FK-SMC) and 59 (FK + DAS) times the baseline NFE at 2.9e3 NFE/s, so one
evaluation set of 1000 particles takes about 1.7 and 0.3 GPU-hours; n = 16 halves both.
No dependencies, no stage selections; K_run = K.
"""
from lavr_plan import GROUPS, N_STEPS, seed_key, select_stage2, select_stage3, unit  # noqa: F401

STAGED = False
REPRO = 's1_fk_c1_K16_base_s0'

CLASSES = (1, 3)
K12 = (16, 64)
ORACLE_CFGS = ('la-stay_L49n16',)
ORACLE_SEEDS = (0, 1)


def units(root):
    out = [unit(1, 'fk', 1, 16, 'base', 0)]
    for g in ('fk', 'das'):
        out += [unit(1, g, c, K, cfg, s) for s in ORACLE_SEEDS for K in K12 for c in CLASSES for cfg in ORACLE_CFGS]
    return out


def deps(u, all_units):
    return []


def K_run(u, all_units, root):
    return u['K'], None
