"""Unit plan (lavr_run.py --plan bt_plan) of 中点 bridge 估值的超参与同预算比较: FK + DAS, K = 64, classes 1 and 3,
btn.py's sampler (oan.py's per-run streams).

Particle-count curve: base and kp2 at seeds 6-11 (seeds 0-5 come from the smc-odenoise-allnode run, same streams and
code path), one rerun of base at class 1, seed 0 for the bit-identity check against that run, kp4 and kp8 at seeds
0-11. Score configs: the frozen list in bt_frozen.json next to this file ({"configs": [config name, ...]}), seeds
0-11; without the file the plan has the curve units only. BT_CFGS (space-separated names) replaces the frozen list
(smoke and throughput runs in their own root). BT_SET = 'curve' or 'scores' restricts the plan to one part.
Unit names and seed keys of lavr_plan. Order: the check unit, then every score config at seed 0 of both classes, then
the remaining units seed-major.
"""
import json
import os
from pathlib import Path

from lavr_plan import GROUPS, N_STEPS, seed_key, select_stage2, select_stage3, unit  # noqa: F401

STAGED = False
SAMPLER = 'btn'
K = 64
CLASSES = (1, 3)
SEEDS = range(12)
FROZEN = Path(__file__).with_name('bt_frozen.json')


def score_cfgs():
    if os.environ.get('BT_CFGS'):
        return os.environ['BT_CFGS'].split()
    return json.loads(FROZEN.read_text())['configs'] if FROZEN.exists() else []


def units(root):
    part = os.environ.get('BT_SET', 'all')
    out = []
    if part in ('all', 'curve'):
        out.append(unit(1, 'das', 1, K, 'base', 0))
    cfgs = score_cfgs() if part in ('all', 'scores') else []
    out += [unit(1, 'das', c, K, cfg, 0) for cfg in cfgs for c in CLASSES]
    for s in SEEDS:
        if part in ('all', 'curve'):
            curve = ('base', 'kp2', 'kp4', 'kp8') if s >= 6 else ('kp4', 'kp8')
            out += [unit(1, 'das', c, K, cfg, s) for cfg in curve for c in CLASSES]
        if s > 0:
            out += [unit(1, 'das', c, K, cfg, s) for cfg in cfgs for c in CLASSES]
    return out


def smoke(us):
    return [u for u in us if u['seed'] == 0 and u['cfg'].startswith('bt-')]


def deps(u, all_units):
    return []


def K_run(u, all_units, root):
    return (int(u['cfg'][2:]) if u['cfg'].startswith('kp') else 1) * u['K'], None
