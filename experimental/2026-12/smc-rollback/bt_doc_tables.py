"""Markdown tables of the results document (中点 bridge 估值的超参与同预算比较) from the JSON of bt_select.py (stage1,
stage2, stage3, report) and bt_summary.py (tables.json). Prints to stdout, one block per table.
Usage: python bt_doc_tables.py --offline <offline analysis dir> --e2e <e2e analysis dir>
"""
import argparse
import json
import math
from pathlib import Path

import bt_lib as L

RULE_NAME = {'r0.1': '$\\rho=0.1$', 'r0.2': '$\\rho=0.2$', 'r0.3': '$\\rho=0.3$', 'r0.4': '$\\rho=0.4$',
             'r0.5': '$\\rho=0.5$', 'r0.6': '$\\rho=0.6$', 'r0.7': '$\\rho=0.7$', 'a4': '$s_0=4$', 'a8': '$s_0=8$',
             'a12': '$s_0=12$', 'x2': '$x=2$', 'x4': '$x=4$', 'x8': '$x=8$', 'x16': '$x=16$', 'old': '旧规则'}
SHOW = ('r0.1', 'r0.2', 'r0.3', 'r0.4', 'r0.5', 'r0.6', 'r0.7', 'a4', 'a8', 'a12', 'x2', 'x4', 'x8', 'x16', 'old')


def desc(name):
    """Descriptive name of a config name (bt-... or a bt_lib cfg_name)."""
    n = name.replace('bt-', '')
    stop = n.endswith('-stop')
    n = n.replace('-stop', '')
    if n in ('base', 'kp2', 'kp4', 'kp8'):
        return {'base': 'FK + DAS', 'kp2': '2 倍粒子', 'kp4': '4 倍粒子', 'kp8': '8 倍粒子'}[n]
    parts = n.split('-')
    B = int(parts[0][1:])
    est = parts[1]
    if est == 'ch':
        out = f'一步 children，$N={B}$'
        if len(parts) > 2:
            out = '泰勒 children（' + ('封顶' if parts[2] == 'taycap' else '对数正态') + '）'
        return out
    rule = RULE_NAME[parts[2]]
    eta = float(parts[3][1:])
    var = parts[4] if len(parts) > 4 else None
    fam = est.rstrip('0123456789')
    p = est[len(fam):]
    base = {'oj': f'一跳 bridge，$n={B}$', 'ode': f'ODE 端点 bridge $({p},{B + 1 - int(p) if p else 0})$',
            'mj': f'多跳 bridge $({p},{B // int(p) if p else 0})$',
            'pb': f'pilot + bridge $({p},{B // (int(p) + 1) if p else 0})$'}[fam]
    out = f'{base}，{rule}' + (f'，$\\eta={eta:g}$' if eta != 1 else '')
    if var:
        out += '，' + {'ptraw': '原始点端点', 'ptcor': '系数修正点端点', 'fwd': '前向加噪', 'taycap': '泰勒（封顶）',
                      'tayln': '泰勒（对数正态）'}[var]
    if stop:
        out += '，加停用规则'
    return out


def f2(x):
    return '—' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.2f}'


def ratio(r):
    return f"{r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--offline', required=True)
    ap.add_argument('--e2e', default=None)
    a = ap.parse_args()
    off = Path(a.offline)
    s1 = json.loads((off / 'stage1.json').read_text())
    s2 = json.loads((off / 'stage2.json').read_text())
    rep = json.loads((off / 'report.json').read_text())
    # S1: group 1 full statistics
    print('### S1')
    for B in L.BUDGETS:
        print(f'\n$B={B}$\n\n| 读数规则 | NRM | Spearman | $\\mathfrak m/\\mathfrak m^\\star$ | 事件 NRM | 类 1 NRM | 类 3 NRM |')
        print('|---|---|---|---|---|---|---|')
        g = rep['g1'][f'B{B}']
        for r in SHOW + ('children',):
            v = g[r]
            nm = RULE_NAME.get(r, f'一步 children，$N={B}$')
            print(f"| {nm} | {f2(v['NRM'])} | {f2(v['rho'])} | {math.exp(v['lsm']):.2f} | {f2(v['event_NRM'])} | "
                  f"{f2(v['per_class_NRM']['1'])} | {f2(v['per_class_NRM']['3'])} |")
    # per-rule best allocation
    print('\n### per-rule best allocation')
    print('| 读数规则 | ' + ' | '.join(f'$B={B}$' for B in (4, 8, 12)) + ' |')
    print('|---|---|---|---|')
    for r in SHOW:
        cells = []
        for B in (4, 8, 12):
            v = s1['grid'][f'B{B}']['per_rule'][r]
            cells.append(f"{desc(v['best']).split('，')[0]} {v['nrm']:.2f}（{len(v['indist'])}）")
        print(f'| {RULE_NAME[r]} | ' + ' | '.join(cells) + ' |')
    # selection rows
    print('\n### selection')
    for key in ('B1', 'B4', 'B8', 'B12', 's14', 'alt12'):
        v = s1['select'][key]
        top = next(x for x in v['indist'] if x['cfg'] == v['top'])
        sel = next(x for x in v['indist'] if x['cfg'] == v['selected'])
        ev = next(x for x in v['event_check'] if x['cfg'] == v['frozen'])
        sig = [x['cfg'] for x in v['event_check'] if x['ci'][0] > 0]
        print(f"| {key} | {desc(v['top'])} {top['nrm']:.2f} | {desc(v['selected'])} {sel['nrm']:.2f} "
              f"[{sel['ci_vs_top'][0]:+.2f}, {sel['ci_vs_top'][1]:+.2f}] | {len(v['indist'])} | {len(sig)} | "
              f"{desc(v['frozen'])} | {ev['event_nrm']:.2f} |")
    # eta
    print('\n### eta')
    for key, v in s2['eta'].items():
        print(key, {k: (round(v['nrm12'][k], 2), round(v['event_nrm'][k], 2)) for k in v['nrm12']},
              [(x['cfg'], round(x['diff_vs_selected'], 3), [round(c, 3) for c in x['ci']]) for x in v['event_check']])
    if a.e2e:
        t = json.loads((Path(a.e2e) / 'tables.json').read_text())
        print('\n### e2e cells')
        for m, v in t['cells'].items():
            print(f"| {desc(m)} | {v['1']['x'][0]:.2f} / {v['3']['x'][0]:.2f} | {v['1']['kid'][0]:.2f} ± {v['1']['kid'][1]:.2f} | "
                  f"{v['3']['kid'][0]:.2f} ± {v['3']['kid'][1]:.2f} | {v['1']['cmmd'][0]:.1f} / {v['3']['cmmd'][0]:.1f} |")
        print('\n### pairs')
        for name, v in t['pairs'].items():
            r = v['res']
            print(f"| {name} | {desc(v['m'])} / {desc(v['r'])} | " + ' | '.join(
                ratio(r[c][k]['all']) for k in ('kid', 'cmmd') for c in ('1', '3')) + ' | ' + ' | '.join(
                f"{r[c]['kid'][sub]['ratio']:.2f}" for c in ('1', '3') for sub in ('0-5', '6-11')) + ' |')
        print('\n### old verdict (seed means, 2 sqrt((sd_a^2 + sd_b^2) / n))')
        for name, v in t['pairs'].items():
            cm, cr = t['cells'].get(v['m']), t['cells'].get(v['r'])
            if not cm or not cr:
                continue
            sides = {}
            for k in ('kid', 'cmmd'):
                for c in ('1', '3'):
                    (ma, sa), (mb, sb) = cm[c][k], cr[c][k]
                    thr = 2 * math.sqrt((sa ** 2 + sb ** 2) / 12)
                    sides[(k, c)] = 'better' if ma < mb - thr else ('worse' if ma > mb + thr else 'tie')
            eff = any(sides[(k, c)] == 'better' and sides[(k, '3' if c == '1' else '1')] != 'worse'
                      for k in ('kid', 'cmmd') for c in ('1', '3'))
            bad = any(sides[(k, c)] == 'worse' and sides[(k, '3' if c == '1' else '1')] != 'better'
                      for k in ('kid', 'cmmd') for c in ('1', '3'))
            verdict = '有效' if eff and not bad else ('更差' if bad and not eff else ('矛盾' if eff else '持平'))
            print(f"| {desc(v['m'])} / {desc(v['r'])} | " + ' | '.join(sides[(k, c)] for k in ('kid', 'cmmd')
                                                                       for c in ('1', '3')) + f' | {verdict} |')
        if 'same_nfe' in t:
            print('\n### same nfe')
            for m, v in t['same_nfe'].items():
                cells = []
                for c in ('1', '3'):
                    for k in ('kid', 'cmmd'):
                        x = v[c][k]
                        if x['R'] is None:
                            cells.append(f"超出（{x['xbar']:.2f}）")
                        else:
                            cells.append(f"{x['R']:.2f} [{x.get('lo', float('nan')):.2f}, {x.get('hi', float('nan')):.2f}]"
                                         + (f"，越界 {x['out_of_range']:.0%}" if x['out_of_range'] > 0 else ''))
                print(f"| {desc(m)} | {v['1']['kid']['xbar']:.2f} / {v['3']['kid']['xbar']:.2f} | " + ' | '.join(cells)
                      + f" | {v['1']['kid']['R_per_seed_interp'] or float('nan'):.2f} / "
                        f"{v['3']['kid']['R_per_seed_interp'] or float('nan'):.2f} |")
        print('\n### holm', t.get('holm_7c'))
        print('\n### stop', json.dumps({c: {k: v for k, v in s.items() if k not in ('stop_t', 'x_stop', 'x_full',
                                                                                    'probes_runs')}
                                        for c, s in t.get('stop', {}).items()}))
        print('\n### segments')
        for m, v in t['segments'].items():
            for c in ('1', '3'):
                for g, x in sorted(v[c].items(), key=lambda kv: kv[0] or ''):
                    print(f"| {desc(m)} | {c} | {g} | {x['events_per_run']:.2f} | {x['nfe_per_event_K']:.1f} | "
                          f"{x['ess_after']:.2f} | {f2(x['tv'])} | {f2(x['dlog'])} |")


if __name__ == '__main__':
    main()
