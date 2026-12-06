"""Tables of metrics_real.py (primary: real images of the class) and metrics_eval.py (secondary: pi*_0) output.

Per (class, scheme): mean ± sd over seeds; floors; rankings; Spearman rank correlation with the terminal ESS over
the 18 runs of a class. A difference between neighbours in a ranking counts as resolved when
|mean_a - mean_b| > 2 sqrt((sd_a^2 + sd_b^2) / n_seeds).
metrics_eval.py rows come from its json, or from the JSON lines of its job log plus a json of the remaining files.
Usage: python metrics_summary.py --real <metrics_real.json> (--pistar <json> | --pistar-log <log> --pistar-rest <json>)
       [--out <summary.md>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

SCHEME = {('', 0.0): '(a) adaptive', ('40,30,20,10', 0.0): '(b) 每 10 步', ('45,40,35,30,25,20,15,10,5', 0.0): '(c) 每 5 步',
          ('', 0.8699): '(d) DAS+adaptive', ('40,30,20,10', 0.8699): '(e) DAS+每 10 步',
          ('45,40,35,30,25,20,15,10,5', 0.8699): '(f) DAS+每 5 步'}
# key, name, multiplier, digits, ranking: 'low' lower is better, 'high' higher is better, 'abs' |value| lower,
# 'ref:<field>' closer to the pi*_0 value of that field, None not ranked
REAL = [('fid', 'FID（真实图像）', 1, 1, 'low'), ('cmmd', 'CMMD（真实图像）×10³', 1, 3, 'low'),
        ('held_acc', '留出 clf 准确率 %', 100, 1, 'high'), ('distinct', 'resample 1000 后不重复数', 1, 0, 'high'),
        ('clip_div', 'CLIP 多样性', 1, 3, 'high'), ('guide_acc', '引导 clf 准确率 %（副）', 100, 1, None),
        ('mean_log_p', '引导 clf 平均 log p（副）', 1, 3, None)]
PISTAR = [('fid_orig', 'FID→π*（原口径，加权）', 1, 1, 'low'), ('fid_r1_w', 'FID_R1 加权', 1, 1, 'low'),
          ('fid_r1_s', 'FID_R1 抽样', 1, 1, 'low'), ('kid_w', 'KID 加权 ×10³', 1, 2, 'low'), ('kid_s', 'KID 抽样 ×10³', 1, 2, 'low'),
          ('cmmd_w', 'CMMD→π* 加权 ×10³', 1, 3, 'low'), ('cmmd_s', 'CMMD→π* 抽样 ×10³', 1, 3, 'low'),
          ('log_r_dev', 'reward 偏差', 1, 3, 'abs'), ('guide_acc', '引导 clf 准确率 %（加权）', 100, 1, 'ref:guide_acc'),
          ('held_acc', '留出 clf 准确率 %（加权）', 100, 1, 'ref:held_acc'), ('ess_final', '终点 ESS', 1, 0, None),
          ('nf40', '$N_{\\rm fam}(40)$', 1, 1, None), ('nf5', '$N_{\\rm fam}(5)$', 1, 0, None),
          ('n_resample', 'resampling 次数', 1, 1, None)]


def ranks(v):
    r = np.empty(len(v))
    r[np.argsort(v)] = np.arange(len(v))
    return r


def spearman(a, b):
    return float(np.corrcoef(ranks(np.asarray(a, float)), ranks(np.asarray(b, float)))[0, 1])


def label(runs):
    for r in runs:
        r['scheme'] = SCHEME[(r['times'], round(r['das_rho'], 4))]
        if 'n_fam' in r:
            r['nf40'], r['nf5'] = r['n_fam'].get('40', np.nan), r['n_fam'].get('5', np.nan)
    return runs


def scheme_tables(runs, cols, title):
    L, stats = [], {}
    for c in (1, 3):
        L += ['', f'### {title}，类 {c}（seed 0–2 的均值 ± 标准差）', '',
              '| 指标 | ' + ' | '.join(SCHEME.values()) + ' |', '|' + ' --- |' * (len(SCHEME) + 1)]
        for key, name, mul, dig, _ in cols:
            cells = []
            for s in SCHEME.values():
                v = np.array([mul * r[key] for r in runs if r['class'] == c and r['scheme'] == s], float)
                stats[(c, s, key)] = (v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan, len(v))
                cells.append(f"{v.mean():.{dig}f} ± {v.std(ddof=1):.{dig}f}" if len(v) > 1 else f"{v.mean():.{dig}f}")
            L.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    return L, stats


def rankings(stats, cols, refs):
    L = []
    for c in (1, 3):
        for key, name, mul, dig, rule in cols:
            if rule is None:
                continue
            ss = list(SCHEME.values())
            m = {s: stats[(c, s, key)] for s in ss}
            if rule == 'low':
                val = lambda s: m[s][0]
            elif rule == 'high':
                val = lambda s: -m[s][0]
            elif rule == 'abs':
                val = lambda s: abs(m[s][0])
            else:
                target = 100 * refs[str(c)][rule[4:]]
                val = lambda s, t=target: abs(m[s][0] - t)
            order = sorted(ss, key=val)
            parts = [order[0].split(' ')[0]]
            for a, b in zip(order, order[1:]):
                se = 2 * np.sqrt((m[a][1] ** 2 + m[b][1] ** 2) / min(m[a][2], m[b][2]))
                parts.append(('>' if val(b) - val(a) > se else '≈') + b.split(' ')[0])
            L.append(f"- 类 {c} {name}：{' '.join(parts)}")
    return L


def ess_corr(runs, cols, ess_of):
    L = ['| 类 | ' + ' | '.join(n for k, n, _, _, _ in cols) + ' |', '|' + ' --- |' * (len(cols) + 1)]
    for c in (1, 3):
        rs = [r for r in runs if r['class'] == c]
        ess = [ess_of[r['file']] for r in rs]
        L.append(f'| {c} | ' + ' | '.join(f"{spearman([r[k] for r in rs], ess):+.2f}" for k, _, _, _, _ in cols) + ' |')
    return L


def load_pistar(args):
    if args.pistar:
        return json.loads(Path(args.pistar).read_text())
    d = {'reference': {}, 'floors': [], 'runs': []}
    for line in Path(args.pistar_log).read_text().splitlines():
        if not line.startswith('{'):
            continue
        r = json.loads(line)
        if 'ess_all' in r:
            d['reference'][str(r['class'])] = r
        elif 'rep' in r:
            d['floors'].append(r)
        elif 'fid_orig' in r:
            d['runs'].append(r)
    rest = json.loads(Path(args.pistar_rest).read_text())
    done = {r['file'] for r in d['runs']}
    d['runs'] += [r for r in rest['runs'] if r['file'] not in done]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real', required=True)
    ap.add_argument('--pistar', default=None)
    ap.add_argument('--pistar-log', default=None)
    ap.add_argument('--pistar-rest', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    real = json.loads(Path(args.real).read_text())
    pst = load_pistar(args)
    rr, pr = label(real['runs']), label(pst['runs'])
    ess_of = {r['file']: r['ess_final'] for r in pr}
    L = [f'运行数：真实图像口径 {len(rr)}，π*_0 口径 {len(pr)}。', '', '## 主口径：该类 CIFAR-10 训练集图像为参照，multinomial resample 1000 个等权样本', '',
         '### 噪声底（真实对真实：该类测试集图像）', '', '| 类 | 方式 | 不重复数 | FID | CMMD ×10³ | 留出 clf 准确率 % | CLIP 多样性 |', '|' + ' --- |' * 7]
    for c in (1, 3):
        fl = [f for f in real['floors'] if f['class'] == c]
        a = [f for f in fl if f['kind'] == 'test_all'][0]
        L.append(f"| {c} | 测试集 1000 张 | {a['distinct']} | {a['fid']:.2f} | {a['cmmd']:.3f} | {100 * a['held_acc']:.1f} | {a['clip_div']:.3f} |")
        b = [f for f in fl if f['kind'] == 'test_resample']
        g = lambda k, mul=1: np.array([mul * f[k] for f in b], float)
        L.append(f"| {c} | 测试集 resample 1000（5 次） | {g('distinct').mean():.0f} | {g('fid').mean():.2f} ± {g('fid').std(ddof=1):.2f} "
                 f"| {g('cmmd').mean():.3f} ± {g('cmmd').std(ddof=1):.3f} | {g('held_acc', 100).mean():.1f} | {g('clip_div').mean():.3f} |")
    t, st_real = scheme_tables(rr, REAL, '主口径')
    L += t + ['', '### 排序（好者在前；「>」差异超过 seed 间波动，「≈」未分开）', ''] + rankings(st_real, REAL, pst['reference'])
    L += ['', '### 与终点 ESS 的 Spearman 秩相关（每类 18 个运行）', ''] + ess_corr(rr, REAL, ess_of)
    L += ['', '## 副口径：π*_0 参照（8 万个 base 样本按 p(c|x) 加权）', '',
          '| 类 | ESS（全部） | ESS（R1） | ESS（R2） | $\\mathbb E[\\lambda\\log p]$ | 引导 clf 准确率 % | 留出 clf 准确率 % | FID(R1, 全部) |',
          '|' + ' --- |' * 8]
    for c, ref in sorted(pst['reference'].items()):
        L.append(f"| {c} | {ref['ess_all']:.0f} | {ref['ess_r1']:.0f} | {ref['ess_r2']:.0f} | {ref['log_r']:.3f} "
                 f"| {100 * ref['guide_acc']:.1f} | {100 * ref['held_acc']:.1f} | {ref['fid_r1_vs_all']:.2f} |")
    L += ['', '### 噪声底（从 R2 按权重抽 n 个，5 次）', '', '| 类 | n | 不重复数 | FID_R1 | KID ×10³ | CMMD→π* ×10³ |', '|' + ' --- |' * 6]
    for c in (1, 3):
        for n in sorted({f['n'] for f in pst['floors']}):
            fs = [f for f in pst['floors'] if f['class'] == c and f['n'] == n]
            g = lambda k: np.array([f[k] for f in fs], float)
            L.append(f"| {c} | {n} | {g('distinct').mean():.0f} | {g('fid_r1').mean():.2f} ± {g('fid_r1').std(ddof=1):.2f} "
                     f"| {g('kid').mean():.3f} ± {g('kid').std(ddof=1):.3f} | {g('cmmd').mean():.3f} ± {g('cmmd').std(ddof=1):.3f} |")
    t, st_p = scheme_tables(pr, PISTAR, '副口径')
    L += t + ['', '### 排序', ''] + rankings(st_p, PISTAR, pst['reference'])
    L += ['', '### 与终点 ESS 的 Spearman 秩相关', ''] + ess_corr(pr, PISTAR[:10], ess_of)
    text = '\n'.join(L)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
