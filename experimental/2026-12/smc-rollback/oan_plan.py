"""Unit plan (lavr_run.py --plan oan_plan) of ODE 终点加噪全节点打分的修正与 bridge 变体: FK + DAS, K = 64, classes 1
and 3, seeds 0-5, every config under oan.py's per-run streams (base, kp2 and resc0.5 rerun).

Unit names and seed keys of lavr_plan (initial noise shared with the earlier batches at the same seed).
Order: every config at seed 0 of both classes (smoke and budget estimate), then seeds 1-5 seed-major with the
old-tempering ablation last of each seed.
"""
import os

from lavr_plan import GROUPS, N_STEPS, seed_key, select_stage2, select_stage3, unit  # noqa: F401

STAGED = False
SAMPLER = 'oan'
K = 64
# multi-jump bridge config (all-mj<M>n<N>, the (M, N) of highest mean NRM in oan_offline_summary.py), from the
# environment of the job that runs it; without OAN_MJ the plan has no multi-jump units
MJ_CFG = os.environ.get('OAN_MJ')
# pilot-then-bridge config (all-pb<k>n<N>, the k of highest mean NRM in oan_offline_summary.py), from OAN_PB
PB_CFG = os.environ.get('OAN_PB')
CLASSES = (1, 3)
METHODS = tuple(c for c in ('base', 'kp2', 'resc0.5', 'all-fwd', 'all-bridge', 'all-ch23', 'all-fwd-m1', 'all-bridge-m1',
                            'all-bridge-m1-half-n23', MJ_CFG, PB_CFG, 'all-fwd-oldtemp') if c)
SEEDS = range(6)


def units(root):
    return [unit(1, 'das', c, K, cfg, s) for s in SEEDS for cfg in METHODS for c in CLASSES]


def smoke(us):
    return [u for u in us if u['seed'] == 0]


def deps(u, all_units):
    return []


def K_run(u, all_units, root):
    return (int(u['cfg'][2:]) if u['cfg'].startswith('kp') else 1) * u['K'], None
