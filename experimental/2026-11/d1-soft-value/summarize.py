"""Tables of a block-1 run: python summarize.py <results/run_id>  ->  <results/run_id>/summary.md"""
import json
import sys
from pathlib import Path


def f(v, p=3):
    if v is None:
        return '—'
    if isinstance(v, bool):
        return '✓' if v else '✗'
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return str(v)
    return f'{v:.{p}g}'


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


def main(run_dir):
    run = Path(run_dir)
    res = json.loads((run / 'block1.json').read_text())
    meta = json.loads((run / 'metadata.json').read_text())
    md = [f'# 块 1 运行 {run.name}', '',
          f"commit `{meta['git']['commit']}`，dirty={meta['git']['dirty']}，host `{meta['host']}`，"
          f"reps_scale={meta['reps_scale']}，峰值 RSS {meta['peak_rss_mb']:.0f} MB，"
          + '，'.join(f'{k} {v:.0f} s' for k, v in meta['seconds'].items()), '',
          '| 问题 | d | log Z | 1+χ² |', '|---|---|---|---|']
    md += [f"| {k} | {v['d']} | {v['log_z']:.3f} | {v['chi2_plus_1']:.3g} |" for k, v in meta['problems'].items()]
    md.append('')
    md.append('噪声档：' + '，'.join(f"t={l['t']}（ᾱ={l['abar']:.4f}）" for l in meta['abar_levels']))

    if 'zero' in res:
        z = res['zero']
        md += ['', f"## 零检验（R ≡ 1）：{f(z['pass'])}", '',
               f"五个同池估计量在全部问题与噪声档上的 max|ĝ| = {z['max_abs_pool_estimators']!r}；"
               f"对照：β=0（以模型 score 作第二项）的 max|ĝ| 最大为 {max(r['model_score_beta0'] for r in z['rows']):.3g}。"]

    if 'rate' in res:
        r = res['rate']
        md += ['', f"## 均方误差随粒子数（每池 n 个）：{f(r['pass'])}", '']
        by = {(x['problem'], x['abar'], x['n']): x for x in r['rows']}
        ns = sorted({x['n'] for x in r['rows']})
        rows = []
        for s in r['summary']:
            k = s['estimator']
            mse = [f(by[(s['problem'], s['abar'], n)][f'mse_{k}']) for n in ns]
            if k == 'concatenated':
                rows.append([s['problem'], f(s['abar']), k, *mse, '—', '—', '—', '—'])
            else:
                rows.append([s['problem'], f(s['abar']), k, *mse, f(s['slope_all']), f(s['slope_last']),
                             f"{s['ratio_at_max_n']:.3f} ± {s['rel_se_at_max_n'] * s['ratio_at_max_n']:.3f}",
                             f(s['pass']) + ('' if s['gated'] else '（不设门槛）')])
        md.append(table(['问题', 'ᾱ', '估计量', *[f'MSE n={n}' for n in ns], '斜率（三点）', '斜率（末两点）',
                         f'实测/预测 n={ns[-1]}（±1 SE）', '通过'], rows))
        md += ['', 'BAR 混池权重的有效样本数（查询中位数，每池 n 个）：']
        md.append(table(['问题', 'ᾱ', *[f'n={n}' for n in ns], '平均 ‖g‖²'],
                        [[p, f(a), *[f(by[(p, a, n)]['ess_mix_median']) for n in ns], f(by[(p, a, ns[0])]['mean_sq_grad'])]
                         for p, a in sorted({(x['problem'], x['abar']) for x in r['rows']})]))

    if 'reference' in res:
        r = res['reference']
        md += ['', f"## 推导文档 02 的一维核算（{r['reps']} 次重复）", '']
        md.append(table(['β', 'ᾱ', '估计量', '文档值', '实测', '标准误'],
                        [[f(x['beta']), f(x['abar']), x['estimator'], f(x['quoted']), f(x['measured']), f(x['se'])]
                         for x in r['rows']]))

    if 'mismatch' in res:
        r = res['mismatch']
        md += ['', f"## 来源失配的一阶预测：{f(r['pass'])}", '',
               '一阶式在最小两档 KL 上的相对误差与比值（应约为 √10≈3.16），以及相对误差不超过 0.2 的最大 KL：', '']
        md.append(table(['问题', '类型', 'ᾱ', '相对误差（最小 KL）', '比值', '成立至 KL', '通过'],
                        [[g['problem'], g['kind'], f(g['abar']), f(g['rel_err_smallest_kl']), f(g['convergence_ratio']),
                          f(g['valid_up_to_kl']), f(g['pass'])] for g in r['groups']]))
        md += ['', '逐档：偏差相对 ‖g‖、一阶式 / 线性泛函 ∫H d(p_eff−p_0) 的相对误差、B–c 与拼接池的偏差（相对 BAR 混池），'
               'Monte Carlo 均值偏离（以标准误计）、池上诊断量相对真实偏差与相对恒等式的误差、诊断量的标准差相对偏差：', '']
        rows = []
        for x in r['rows']:
            rows.append([x['problem'], x['kind'], f(x['kl']), f(x['eps']), f(x['abar']), f(x['bias_mix_over_grad']),
                         f(x['rel_err_first_order_mix']), f(x['rel_err_linear_functional_mix']),
                         f(x['rms_bias_tilt_mirror'] / x['rms_bias_mix']),
                         f(x['rms_bias_concatenated'] / x['rms_bias_mix']),
                         f(x['rms_concat_minus_mix'] / x['rms_bias_mix']),
                         f(x.get('mc_bias_deviation_over_se')), f(x.get('rel_err_pool_diagnostic_mean')),
                         f(x.get('rel_err_pool_diagnostic_vs_linear_functional')), f(x.get('pool_diagnostic_sd_over_bias'))])
        md.append(table(['问题', '类型', 'KL', 'ε', 'ᾱ', '‖偏差‖/‖g‖', '一阶式', '线性泛函', 'B–c/混池', '拼接/混池',
                         '‖拼接−混池‖/混池', 'MC 偏离/SE', '诊断 vs 真', '诊断 vs 线性泛函', '诊断 sd/偏差'], rows))

    if 'loss' in res:
        r = res['loss']
        md += ['', f"## 配对留出损失的恒等式：{f(r['pass'])}（max |z| = {r['max_abs_z']:.2f}）", '']
        rows = []
        for x in r['rows']:
            for k in ('mix_vs_lidar', 'mix_vs_zero'):
                y = x[k]
                rows.append([x['problem'], f(x['abar']), k, f(y['D']), f(y['D_se']), f(y['oracle']), f(y['z'])])
        md.append(table(['问题', 'ᾱ', '比较', 'D 均值', 'D 标准误', '闭式 E[M‖·‖²] 之差', 'z'], rows))
        md += ['', table(['问题', 'ᾱ', 'c*（由 R、S 估计）', 'c*（闭式）'],
                         [[x['problem'], f(x['abar']), f(x['c_star_mix']), f(x['c_star_mix_oracle'])] for x in r['rows']])]
    (run / 'summary.md').write_text('\n'.join(md) + '\n')


if __name__ == '__main__':
    main(sys.argv[1])
