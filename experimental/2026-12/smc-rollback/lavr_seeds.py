"""Unit plan (lavr_run.py --plan lavr_seeds) of the added K = 1000 seeds of lookahead 降方差 stage 3, FK + DAS only:
base, la-reuse_L4n4 and kpA at seeds 6-17, classes 1 and 3, seed-major so that a stopped queue leaves whole seeds.
kpA keeps the particle count of stage 3 (K_run per class in kpA.json of the run root, written from the stage-3 kpA
units of smc-lookahead-vr), so the added seeds pair with seeds 0-5.
"""
import json
from pathlib import Path

from lavr_plan import GROUPS, N_STEPS, seed_key, select_stage2, select_stage3, unit  # noqa: F401

SEEDS = range(6, 18)
CLASSES = (1, 3)
CFGS = ('base', 'la-reuse_L4n4', 'kpA')


def units(root):
    return [unit(3, 'das', c, 1000, cfg, s) for s in SEEDS for c in CLASSES for cfg in CFGS]


def deps(u, all_units):
    return []


def K_run(u, all_units, root):
    if u['cfg'] != 'kpA':
        return u['K'], None
    k = json.loads((Path(root) / 'kpA.json').read_text())[str(u['cls'])]
    return int(k), {'kpA_from': 'stage 3 of smc-lookahead-vr'}
