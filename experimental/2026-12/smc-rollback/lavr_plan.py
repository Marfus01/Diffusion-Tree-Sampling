"""Units, dependencies and stage selections of lookahead 降方差_实验计划 §3 (stages 1-3, end-to-end).

Stage 1: groups fk, das x classes 1, 3 x K in (16, 64) x seeds 0-2 x 14 configs at the center (L, n) of stage 0
(center.json in the run root): base, kp2/kp4/kp8 (base with m K particles per run), la-reuse, la-regen,
defplug0.1/0.3, def0.1-reuse, def0.3-reuse, anti-reuse, rms-reuse, crn-regen, alloc-regen.
Stage 2 (after stage 1, stage2.json): per group the arm B_g (rule below); la-reuse and B_g on L in (1, 4, 10) x
n in (2, 4, 8) without the center (alloc arms without n = 2), and kp12; same groups, classes, K and seeds.
Stage 3 (after stage 2, stage3.json): K = 1000, seeds 0-5: base, la-reuse and B_g at their best (L, n) of stage 2,
and kpA, base with K_run = round(max NFE per run of the two / 50) particles (waits for them).

Score of a config against a reference at a (group, class, K): q = sqrt(mean KID / mean KID_ref * mean CMMD /
mean CMMD_ref), means over seeds of the pi*_0 KID and CMMD, values below 1e-3 (x10^3 units) set to 1e-3; the score
over cells is the geometric mean of q over classes and K.
B_g: every technique arm (def*, anti, rms against la-reuse; crn, alloc against la-regen) is scored against its
reference; the best arm (lowest score) is B_g, unless at least two arms of its continuation score below 1, in which
case B_g combines them (one def, the better alpha; crn and alloc are not combined: the worse is dropped).
Best (L, n) of an arm: lowest score against the particle-count curve (base, kp2, kp4, kp8, kp12; log metric
linear in log mean NFE ratio between neighbouring points, the end segments extended beyond them).
"""
import json
import math
from pathlib import Path

N_STEPS = 50
GROUPS = {'fk': 0.0, 'das': 0.8699}
CLASSES = (1, 3)
K12 = (16, 64)
TECH_REUSE = ('def0.1', 'def0.3', 'anti', 'rms')
TECH_REGEN = ('crn', 'alloc')
GRID_L = (1, 4, 10)
GRID_N = (2, 4, 8)


def unit(stage, group, c, K, cfg, seed):
    return {'name': f's{stage}_{group}_c{c}_K{K}_{cfg}_s{seed}', 'stage': stage, 'group': group, 'cls': c, 'K': K,
            'cfg': cfg, 'seed': seed, 'R': math.ceil(1000 / K)}


def la(techs, cont, L, n):
    return f"{'+'.join(techs) if techs else 'la'}-{cont}_L{L}n{n}"


def stage1_cfgs(L, n):
    return (['base', 'kp2', 'kp4', 'kp8', la((), 'reuse', L, n), la((), 'regen', L, n), 'defplug0.1', 'defplug0.3']
            + [la((t,), 'reuse', L, n) for t in TECH_REUSE] + [la((t,), 'regen', L, n) for t in TECH_REGEN])


def arm_cfg(arm, L, n):
    """arm = (techs tuple, cont)."""
    return la(arm[0], arm[1], L, n)


def arm_valid(arm, n):
    techs = arm[0]
    if 'alloc' in techs and n < 4:
        return False
    return True


def units(root):
    root = Path(root)
    center = json.loads((root / 'center.json').read_text())
    L0, n0 = center['L'], center['n']
    out = []
    for K in K12:
        for s in range(3):
            for g in GROUPS:
                for c in CLASSES:
                    out += [unit(1, g, c, K, cfg, s) for cfg in stage1_cfgs(L0, n0)]
    p2 = root / 'stage2.json'
    if p2.exists():
        sel = json.loads(p2.read_text())
        for K in K12:
            for s in range(3):
                for g in GROUPS:
                    arm = (tuple(sel[g]['techs']), sel[g]['cont'])
                    for c in CLASSES:
                        out.append(unit(2, g, c, K, 'kp12', s))
                        for L in GRID_L:
                            for n in GRID_N:
                                if (L, n) == (L0, n0):
                                    continue
                                out.append(unit(2, g, c, K, la((), 'reuse', L, n), s))
                                if arm != ((), 'reuse') and arm_valid(arm, n):
                                    out.append(unit(2, g, c, K, arm_cfg(arm, L, n), s))
    p3 = root / 'stage3.json'
    if p3.exists():
        sel3 = json.loads(p3.read_text())
        for s in range(6):
            for g in GROUPS:
                for c in CLASSES:
                    cfgs = ['base'] + list(dict.fromkeys(v for v in sel3[g]['cfgs'] if v))
                    out += [unit(3, g, c, 1000, cfg, s) for cfg in cfgs]
                    out.append(unit(3, g, c, 1000, 'kpA', s))
    return out


def deps(u, all_units):
    if u['cfg'] != 'kpA':
        return []
    return [v['name'] for v in all_units if v['stage'] == 3 and v['group'] == u['group'] and v['cls'] == u['cls']
            and v['cfg'] not in ('base', 'kpA')]


def K_run(u, all_units, root):
    cfg = u['cfg']
    if cfg.startswith('kp') and cfg != 'kpA':
        return int(cfg[2:]) * u['K'], None
    if cfg != 'kpA':
        return u['K'], None
    nfe = {}
    for name in deps(u, all_units):
        r = json.loads((Path(root) / 'units' / f'{name}.json').read_text())
        nfe[name] = r['nfe_per_run']
    # align to the most expensive config of the cell, averaged over the seeds of that config
    by_cfg = {}
    for name, v in nfe.items():
        cfg_name = name.split('_K1000_')[1].rsplit('_s', 1)[0]
        by_cfg.setdefault(cfg_name, []).append(v)
    top = max(sum(v) / len(v) for v in by_cfg.values())
    return int(round(top / N_STEPS)), {'nfe_per_run_by_cfg': {k: sum(v) / len(v) for k, v in by_cfg.items()}}


def seed_key(u):
    return u['seed'] * 1_000_003 + u['K'] * 101 + u['cls'] * 7 + (3 if u['group'] == 'das' else 0)


# ---- stage selections ----

def load(root, stage):
    out = {}
    for p in (Path(root) / 'units').glob(f's{stage}_*.json'):
        r = json.loads(p.read_text())
        out[r['unit']['name']] = r
    return out


def cell_means(res, stage, g, c, K, cfg):
    v = [r for r in res.values() if r['unit']['group'] == g and r['unit']['cls'] == c and r['unit']['K'] == K
         and r['unit']['cfg'] == cfg]
    if not v:
        return None
    return {'kid': max(sum(r['metrics']['kid_pi'] for r in v) / len(v), 1e-3),
            'cmmd': max(sum(r['metrics']['cmmd_pi'] for r in v) / len(v), 1e-3),
            'nfe': sum(r['nfe_per_run_ratio_base'] for r in v) / len(v), 'n': len(v)}


def score_vs(res, g, cfg, ref_fn, Ks):
    logs = []
    for c in CLASSES:
        for K in Ks:
            a = cell_means(res, None, g, c, K, cfg)
            ref = ref_fn(g, c, K, a)
            if a is None or ref is None:
                continue
            logs.append(0.5 * (math.log(a['kid'] / ref['kid']) + math.log(a['cmmd'] / ref['cmmd'])))
    return math.exp(sum(logs) / len(logs)) if logs else None


def select_stage2(root):
    root = Path(root)
    center = json.loads((root / 'center.json').read_text())
    L0, n0 = center['L'], center['n']
    res = load(root, 1)
    out = {}
    for g in GROUPS:
        scores = {}
        for t in TECH_REUSE + TECH_REGEN:
            cont = 'reuse' if t in TECH_REUSE else 'regen'
            ref_cfg = la((), cont, L0, n0)
            scores[t] = score_vs(res, g, la((t,), cont, L0, n0),
                                 lambda gg, c, K, a, rc=ref_cfg: cell_means(res, None, gg, c, K, rc), K12)
        valid = {t: v for t, v in scores.items() if v is not None}
        best = min(valid, key=valid.get)
        cont = 'reuse' if best in TECH_REUSE else 'regen'
        pool = TECH_REUSE if cont == 'reuse' else TECH_REGEN
        members = [t for t in pool if valid.get(t) is not None and valid[t] < 1]
        defs = [t for t in members if t.startswith('def')]
        if len(defs) > 1:
            drop = max(defs, key=valid.get)
            members.remove(drop)
        if 'crn' in members and 'alloc' in members:
            members.remove(max(('crn', 'alloc'), key=valid.get))
        techs = sorted(members, key=lambda t: (t != 'anti', t != 'crn', t != 'rms', t)) if len(members) >= 2 else [best]
        out[g] = {'techs': techs, 'cont': cont, 'scores': scores, 'best_single': best,
                  'rule': 'lowest score vs own lookahead reference; combine when >= 2 arms of its continuation < 1'}
    return out


def curve(res_all, g, c, K):
    pts = []
    for cfg, m in (('base', 1), ('kp2', 2), ('kp4', 4), ('kp8', 8), ('kp12', 12)):
        a = cell_means(res_all, None, g, c, K, cfg)
        if a is not None:
            pts.append((math.log(a['nfe']), math.log(a['kid']), math.log(a['cmmd'])))
    return sorted(pts)


def interp(pts, x):
    """Linear interpolation of (log KID, log CMMD) in log NFE ratio; end segments extended beyond the points."""
    if len(pts) < 2:
        return None
    seg = len(pts) - 2
    for i in range(len(pts) - 1):
        if x <= pts[i + 1][0]:
            seg = i
            break
    (x0, k0, c0), (x1, k1, c1) = pts[seg], pts[seg + 1]
    f = (x - x0) / (x1 - x0)
    return {'kid': math.exp(k0 + f * (k1 - k0)), 'cmmd': math.exp(c0 + f * (c1 - c0))}


def select_stage3(root):
    root = Path(root)
    center = json.loads((root / 'center.json').read_text())
    L0, n0 = center['L'], center['n']
    sel2 = json.loads((root / 'stage2.json').read_text())
    res = {**load(root, 1), **load(root, 2)}
    out = {}
    for g in GROUPS:
        arms = {'la': ((), 'reuse'), 'B': (tuple(sel2[g]['techs']), sel2[g]['cont'])}
        pick, table = [], {}
        for key, arm in arms.items():
            best, best_s = None, None
            for L in GRID_L:
                for n in GRID_N:
                    if not arm_valid(arm, n):
                        continue
                    cfg = arm_cfg(arm, L, n)

                    def ref(gg, c, K, a):
                        if a is None:
                            return None
                        return interp(curve(res, gg, c, K), math.log(a['nfe']))
                    s = score_vs(res, g, cfg, ref, K12)
                    table[cfg] = s
                    if s is not None and (best_s is None or s < best_s):
                        best, best_s = cfg, s
            pick.append(best)
        out[g] = {'cfgs': pick, 'scores_vs_curve': table,
                  'rule': 'lowest score vs the interpolated particle-count curve over classes and K in (16, 64)'}
    return out
