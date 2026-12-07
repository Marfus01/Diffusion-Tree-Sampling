"""Unit plan (lavr_run.py --plan lavr_oracle) of the ranking upper bound (排序上界的端到端检验): same K, NFE not matched.

Cells: groups fk, das x classes 1, 3 x K in (16, 64), with the stage-1 unit names and seed keys of lavr_plan, so
seeds 0-2 of base and defplug0.3 from smc-lookahead-vr pair with the units here.
  repro   base, fk, class 1, K = 16, seed 0: must reproduce the smc-lookahead-vr unit of the same name.
  refs    base and defplug0.3 at seeds 3-5.
  oracle  ORACLE_CFGS at ORACLE_SEEDS, seed-major (every cell gets seed s before any cell gets s + 1).
No dependencies, no stage selections; K_run = K.
"""
from lavr_plan import GROUPS, N_STEPS, seed_key, select_stage2, select_stage3, unit  # noqa: F401

CLASSES = (1, 3)
K12 = (16, 64)
REF_CFGS = ('base', 'defplug0.3')
REF_SEEDS = (3, 4, 5)
ORACLE_CFGS = ('la-stay_L49n32', 'def0.3-stay_L49n32')
ORACLE_SEEDS = tuple(range(6))


def units(root):
    out = [unit(1, 'fk', 1, 16, 'base', 0)]
    out += [unit(1, g, c, K, cfg, s) for s in REF_SEEDS for g in GROUPS for K in K12 for c in CLASSES
            for cfg in REF_CFGS]
    out += [unit(1, g, c, K, cfg, s) for s in ORACLE_SEEDS for g in GROUPS for K in K12 for c in CLASSES
            for cfg in ORACLE_CFGS]
    return out


def deps(u, all_units):
    return []


def K_run(u, all_units, root):
    return u['K'], None
