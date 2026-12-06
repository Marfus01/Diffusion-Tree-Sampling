"""The units of wave 1 (实验计划 §2, §3), their order, the NFE alignment of kp / kpp / kppp and the per-set move
summaries.

Order: K = 1000, 16, 64, 250; within a K the rejection units first (the longest), then the other moves and base,
then the aligned controls, which wait for all seeds of the units they are aligned to:
  kp    to the one-shot moves whose extra cost is j - l per slot and event: multichild, is, mh, seqmh, pcn
  kpp   to look;  kppp  to rej (FK + DAS tempering in both classes, FK-SMC in class 3 only)
K_aligned = round(mean over those units of NFE per run / N_STEPS).
"""
import json
import math
from pathlib import Path

N_STEPS = 50
GROUPS = {'fk': 0.0, 'das': 0.8699}
CLASSES = (1, 3)
LEVELS = (1000, 16, 64, 250)
MOVES = ('rej', 'look', 'multichild', 'is', 'mh', 'seqmh', 'pcn', 'restart', 'base')
ALIGN = {'kp': ('multichild', 'is', 'mh', 'seqmh', 'pcn'), 'kpp': ('look',), 'kppp': ('rej',)}


def seeds(K):
    return range(6) if K == 1000 else range(3)


def has_rej(group, c):
    return not (group == 'fk' and c == 1)


def unit(group, c, K, cfg, seed):
    return {'name': f'{group}_c{c}_K{K}_{cfg}_s{seed}', 'group': group, 'cls': c, 'K': K, 'cfg': cfg, 'seed': seed,
            'R': math.ceil(1000 / K)}


def units(only='all'):
    out = []
    smoke = only == 'smoke'
    for K in (1000, 16) if smoke else LEVELS:
        cells = [(s, g, c) for s in (range(1) if smoke else seeds(K)) for g in GROUPS for c in ((3,) if smoke else CLASSES)]
        out += [unit(g, c, K, 'rej', s) for s, g, c in cells if has_rej(g, c)]
        out += [unit(g, c, K, m, s) for s, g, c in cells for m in MOVES if m != 'rej']
        out += [unit(g, c, K, m, s) for s, g, c in cells for m in ALIGN if m != 'kppp' or has_rej(g, c)]
    return out


def deps(u, all_units):
    src = ALIGN.get(u['cfg'])
    if not src:
        return []
    return [v['name'] for v in all_units if v['cfg'] in src and v['group'] == u['group'] and v['cls'] == u['cls']
            and v['K'] == u['K']]


def aligned_K(u, all_units, root):
    if u['cfg'] not in ALIGN:
        return u['K'], None
    nfe = {}
    for name in deps(u, all_units):
        r = json.loads((Path(root) / 'units' / f'{name}.json').read_text())
        nfe[name] = r['nfe_per_run']
    mean = sum(nfe.values()) / len(nfe)
    return int(round(mean / N_STEPS)), {'nfe_per_run_mean': mean, 'from': nfe}


def seed_key(u):
    return u['seed'] * 1_000_003 + u['K'] * 101 + u['cls'] * 7 + (3 if u['group'] == 'das' else 0)


def move_summary(events):
    """Per set: totals over events (each event record covers the runs that resampled at that state)."""
    out = {'n_event_groups': len(events)}
    if not events:
        return out
    w = [e['runs'] for e in events]
    tw = sum(w)

    def wmean(key):
        ks = [(e[key], e['runs']) for e in events if key in e]
        return sum(v * r for v, r in ks) / sum(r for _, r in ks) if ks else None

    for key in ('gap', 'ess_before', 'n_parents', 'mean_a', 'accept', 'disp', 'disp_aw', 'is_ess_frac',
                'sibling_frac', 'other_ancestor_frac'):
        v = wmean(key)
        if v is not None:
            out[key] = v
    out['nfe_moves'] = sum(e['nfe_moves'] for e in events)
    out['run_events'] = tw
    if 'attempts' in events[0]:
        att = sum(e['attempts'] for e in events)
        acc = sum(e['accepted'] for e in events)
        out.update({'rej_attempts': att, 'rej_accepted': acc, 'rej_accept_rate': acc / att if att else None,
                    'rej_capped_runs': sum(e['capped_runs'] for e in events),
                    'rej_filled': sum(e['filled'] for e in events),
                    'rej_a_hat': wmean('a_hat')})
    return out
