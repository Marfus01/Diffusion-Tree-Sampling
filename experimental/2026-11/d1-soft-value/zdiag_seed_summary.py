"""Markdown tables of zdiag_seed.py: per feature space, one row per (class, pool, N) with the three replicates as a / b / c.
Usage: python zdiag_seed_summary.py <zdiag_seed.json> > tables.md
"""
import json
import sys

from e2e_plan import CLASSES, REPS

POOLS, SIZES = ('old', 'new'), (50, 1000)

SPACE_NAME = {'cnx': 'ConvNeXt-tiny 池化特征', 'inc': 'Inception pool3', 'pix': 'RMS 像素距离'}


def trio(vals, fmt):
    return ' / '.join(format(v, fmt) for v in vals)


def main():
    d = json.load(open(sys.argv[1]))
    rows = {(x['space'], x['class'], x['pool'], x['pool_n'], x['rep']): x for x in d['rows']}
    print('\n#### 主表：超额亲近、占用与覆盖\n')
    print('超额 = $(A_r-A_{\\rm null})/\\bar d\'$；「高于 null」为 $A_r$ 的 95% 区间下端高于 null 97.5% 分位的建池次数；'
          '占用为 $q^+$ 经 $B_r$ 与经 $B\'_r$ 划分的有效原子数；recall 与 prec 后为同规模 $\\widehat\\pi^*$ 样本的 null。\n')
    print('| 特征 | 类 | 池 | $N$ | 超额 | 高于 null | 占用 $B_r$ / $B\'_r$ | recall / null | prec（$q^+$）/ null |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for space in SPACE_NAME:
        for c in CLASSES:
            for pool in POOLS:
                for n in SIZES:
                    xs = [rows[space, c, pool, n, r] for r in REPS]
                    above = sum(x['ci'][0] > x['null']['A'][2] for x in xs)
                    print(f'| {space} | {c} | {pool} | {n} '
                          f'| {trio([(x["A"] - x["null"]["A"][0]) / x["d_bp"] for x in xs], "+.3f")} | {above}/3 '
                          f'| ' + ' · '.join(f'{x["neff"]:.1f}/{x["neff_bp"]:.1f}' for x in xs)
                          + ' | ' + ' · '.join(f'{x["rec"]:.2f}/{x["null"]["rec"]:.2f}' for x in xs)
                          + ' | ' + ' · '.join(f'{x["prec_w"]:.2f}/{x["null"]["prec"]:.2f}' for x in xs) + ' |')
    for space in SPACE_NAME:
        print(f'\n#### {SPACE_NAME[space]}\n')
        print('| 类 | 池 | $N$ | ESS($q^+$) | $A_r/\\bar d\'$ | $A_r$ 95% 区间 | null $A/\\bar d\'$ | $A_r$（等权 $q_r$）/$\\bar d\'$ '
              '| 占用 $B_r$ | 占用 $B\'_r$ | 占用 null | prec（$q^+$） | prec null | recall | recall null |')
        print('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
        for c in CLASSES:
            for pool in POOLS:
                for n in SIZES:
                    xs = [rows[space, c, pool, n, r] for r in REPS]
                    ci = ' / '.join(f'[{x["ci"][0] / x["d_bp"]:+.3f}, {x["ci"][1] / x["d_bp"]:+.3f}]' for x in xs)
                    print(f'| {c} | {pool} | {n} | {trio([x["ess_qplus"] for x in xs], ".1f")} '
                          f'| {trio([x["A_rel"] for x in xs], "+.3f")} | {ci} '
                          f'| {trio([x["null"]["A_rel"] for x in xs], "+.3f")} '
                          f'| {trio([x["A_unw"] / x["d_bp"] for x in xs], "+.3f")} '
                          f'| {trio([x["neff"] for x in xs], ".1f")} | {trio([x["neff_bp"] for x in xs], ".1f")} '
                          f'| {trio([x["null"]["neff"] for x in xs], ".0f")} '
                          f'| {trio([x["prec_w"] for x in xs], ".2f")} | {trio([x["null"]["prec"] for x in xs], ".2f")} '
                          f'| {trio([x["rec"] for x in xs], ".2f")} | {trio([x["null"]["rec"] for x in xs], ".2f")} |')
    print('\n#### null 的 $A$ 区间（20 次抽取的 2.5%–97.5%，除以 $\\bar d\'$）\n')
    print('| 特征 | 类 | $N$ | 区间（三次建池） |')
    print('| --- | --- | --- | --- |')
    for space in SPACE_NAME:
        for c in CLASSES:
            for n in SIZES:
                xs = [rows[space, c, 'old', n, r] for r in REPS]
                print(f'| {space} | {c} | {n} | ' + ' / '.join(
                    f'[{x["null"]["A"][1] / x["d_bp"]:+.3f}, {x["null"]["A"][2] / x["d_bp"]:+.3f}]' for x in xs) + ' |')
    print('\n#### 实现核对：$B_r$ 的留出半部替换 tilt 池\n')
    print('| 特征 | 类 | $N$ | ESS | $A/\\bar d\'$ | 95% 区间 | null $A/\\bar d\'$ 区间 | 占用 $S$ | 占用 $S\'$ |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    half = {(x['space'], x['class'], x['pool_n'], x['rep']): x for x in d['half']}
    for space in SPACE_NAME:
        for c in CLASSES:
            for n in SIZES:
                xs = [half[space, c, n, r] for r in REPS]
                ci = ' / '.join(f'[{x["ci"][0] / x["d_bp"]:+.3f}, {x["ci"][1] / x["d_bp"]:+.3f}]' for x in xs)
                nl =' / '.join(f'[{x["null"]["A"][1] / x["d_bp"]:+.3f}, {x["null"]["A"][2] / x["d_bp"]:+.3f}]' for x in xs)
                print(f'| {space} | {c} | {n} | {trio([x["ess_qplus"] for x in xs], ".1f")} '
                      f'| {trio([x["A_rel"] for x in xs], "+.3f")} | {ci} | {nl} '
                      f'| {trio([x["neff"] for x in xs], ".1f")} | {trio([x["neff_bp"] for x in xs], ".1f")} |')
    print('\n#### 实现核对：由存下的特征重算池级指标（括号内为 pooleval.json）\n')
    print('| 类 | $N$ | 池 | 建池 | FID→π* | 留出准确率 |')
    print('| --- | --- | --- | --- | --- | --- |')
    for x in d['feature_checks']:
        print(f'| {x["class"]} | {x["pool_n"]} | {x["pool"]} | {x["rep"]} | {x["fid_target"]:.3f}（{x["fid_target_ref"]:.3f}） '
              f'| {x["heldout_acc"]:.3f}（{x["heldout_acc_ref"]:.3f}） |')
    for c in CLASSES:
        t = next(x for x in d['feature_checks'] if x['class'] == c)
        print(f'\n目标准确率（类 {c}）：{t["target_acc"]:.4f}（{t["target_acc_ref"]:.4f}）')
    print(f'\nmeta: {json.dumps(d["meta"])}')


if __name__ == '__main__':
    main()
