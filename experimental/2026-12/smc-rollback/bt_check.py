"""Engineering checks of btn.py and bt_lib (中点 bridge 估值的超参与同预算比较 「工程检查」). Writes <out>/bt_check.json and
exits non-zero when a check fails.
  cost      bt_lib.check_all over B in (1, 4, 8, 12), the 15 rules, t = 2..49, every allocation, children and the
            variant configs (integer n_t, exact budget, monotone jump times).
  noscore   base and <cfg>@noscore agree bit for bit (terminal states, potentials, weights, draws, ESS, resampling
            counts, N_fam, NFE, event groups), class 1, seed 0, for every config in --cfgs.
  perturb0  <cfg> and <cfg>@perturb0 agree bit for bit on runs 1..R-1 and differ on run 0.
  bridge    along one base chain, the eta = 1 jump from z_t to s = t - 1 against the base step on the same noise.
  point     DDIM point endpoint: the corrected variant against the explicit DDIM-eta(u; t, s) step, and at u = 0 the raw
            variant, the corrected one and the eta = 1 one-jump bridge on the same noise.
  passes    measured forward / backward passes per node against bt_lib.effective on states of the base chain, for the
            listed (config, t) cases (d_t in {1, 3, 5, 6, 7}, ODE with t < m, pilot with k_t = 0, single-trajectory
            configs at B = 4, 8, point endpoint at t in {2, 4}, s_rho at its lower bound 1, Taylor, children).
  prefix    readings of a kernel with n trajectories against the first n columns of the same kernel with more, on 16
            nodes (the offline reuse).
  split     the stopping rule's statistics (btn.stop_stats) against bt_select.stop_stats for n_t = 3, 5, 12 (halves
            1 + 2, 2 + 3, 6 + 6).
  stop      <stop-cfg> with and without the stopping rule: runs never stopped agree bit for bit, a stopped run has the
            unstopped run's scored events up to and including its stop and only plain events after it, and its probe
            count equals those scored events.
Usage: python bt_check.py <L2 model args> --out <dir> [--cfgs 'bt-B12-ode4-r0.5-e0.7 ...']
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

import bt_lib as L
import bt_plan as plan
from btn import BTSampler, parse
from oan_check import per_run, same
from rollback_diag import Classifier, TFGDiffusion, use_tf32
from schedule_diag import das_beta
from wave1 import Model

TOL = 1e-5
PASS_CASES = (
    ('B4-oj-x2-e1', 9), ('B4-mj4-x4-e1', 9), ('B8-mj8-x8-e1', 20), ('B12-mj4-r0.7-e1', 20), ('B8-pb3-x4-e1', 30),
    ('B12-pb3-r0.3-e1', 2), ('B4-pb1-r0.5-e1', 2), ('B12-ode8-r0.5-e1', 5), ('B8-ode8-a4-e1', 3), ('B4-mj4-r0.5-e1', 30),
    ('B4-pb3-r0.5-e1', 30), ('B8-ode8-r0.5-e1', 30), ('B12-oj-r0.7-e1-ptraw', 2), ('B12-oj-r0.7-e1-ptcor', 4),
    ('B12-oj-r0.1-e1', 6), ('B1-oj-r0.5-e0.5', 11), ('B12-mj3-x8-e0.7', 13), ('B12-pb2-x16-e0.3', 40),
    ('B4-oj-r0.5-e1-taycap', 11), ('B4-ode3-a4-e0.7-tayln', 2), ('B4-ch-taycap', 11), ('B8-ch', 7),
    ('B12-ode4-old-e1-fwd', 25), ('B12-mj2-x2-e1', 6), ('B12-pb1-x2-e1', 9), ('B12-mj4-r0.5-e1', 14), ('B8-pb3-r0.5-e1', 14),
)


def run(diff, clf, u, cfg):
    model = Model(diff, clf, u['cls'], 1.0, das_beta(diff.n_steps, plan.GROUPS['das']))
    out = BTSampler(model, parse(cfg), u['R'], u['K'], plan.seed_key(u), u['K']).run()
    out['nfe'] = model.nfe
    return out


def chain_states(diff, ts, K=16, seed=0):
    """{t: (x, mu, eps)} along one base chain of K particles."""
    g = torch.Generator('cuda').manual_seed(seed)
    n = diff.n_steps
    x = diff.prior(K, g).flatten(1)
    out = {}
    with torch.no_grad():
        for j in range(n - 1):
            mu, eps, _ = (v.flatten(1) for v in diff.mean(x.view(-1, *diff.shape), j))
            if n - j in ts:
                out[n - j] = (x.clone(), mu.clone(), eps.clone())
            x = mu + diff.sigma(j) * torch.randn(x.shape, generator=g, device='cuda')
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ('ckpt', 'tfg', 'clf-path', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--clf-kind', default='edadaltocg')
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--cfgs', default='bt-B12-ode4-r0.5-e0.7 bt-B4-mj4-x4-e1 bt-B12-pb1-r0.3-e1')
    ap.add_argument('--stop-cfg', default='bt-B12-mj4-r0.5-e1')
    a = ap.parse_args()
    use_tf32()
    diff = TFGDiffusion(a.model, a.ckpt, a.tfg, a.steps, 'cuda')
    clf = Classifier(a.model, a.clf_kind, a.clf_path, a.tfg, a.preprocess, 'cuda')
    n = diff.n_steps
    res, ok = {}, True
    extra = [parse('bt-' + name)['cfg'] for name, _ in PASS_CASES]
    res['cost_cases'] = L.check_all([c for c in extra if c['fam'] != 'ch'])

    # bridge at s = t - 1 against the base step
    g = torch.Generator('cuda').manual_seed(1)
    x = diff.prior(64, g).flatten(1)
    br = {}
    with torch.no_grad():
        for j in range(n - 1):
            mu, eps, _ = (v.flatten(1) for v in diff.mean(x.view(-1, *diff.shape), j))
            e = torch.randn(x.shape, generator=g, device='cuda')
            if 1 <= j <= n - 2:
                a_t, a_s = diff.abar[j], diff.abar[j + 1]
                z = diff.x0_hat(x, eps, j).clamp(-1, 1)
                br[n - j] = float((L.jump(z, x, a_t, a_s, L.v_st(a_s, a_t), e) - (mu + diff.sigma(j) * e)).abs().max())
            x = mu + diff.sigma(j) * e
    res['bridge_vs_step_maxabs'] = max(br.values())
    ok &= res['bridge_vs_step_maxabs'] < TOL

    # point endpoint
    st = chain_states(diff, {2, 4, 9, 17, 29})
    pt = {}
    with torch.no_grad():
        for t, (x, mu, eps) in st.items():
            j = n - t
            s = L.rule_s('r0.7', t)
            u = max(0, 2 * s - t)
            a_t, a_s, a_u = diff.abar[j], diff.abar[n - s], L.abar_time(diff, u)
            z = diff.x0_hat(x, eps, j).clamp(-1, 1)
            xi = torch.randn(x.shape, generator=g, device='cuda')
            w = L.omega(a_u, a_s, a_t)
            eta2 = w / L.v_st(a_s, a_t)
            cor = L.jump(z, x, a_t, a_s, w, xi)
            ddim = (math.sqrt(a_s) * z + math.sqrt(1 - a_s - eta2 * L.v_st(a_s, a_t)) * L.eps_c(x, z, a_t)
                    + math.sqrt(eta2 * L.v_st(a_s, a_t)) * xi)
            xu = math.sqrt(a_u) * z + math.sqrt(1 - a_u) * L.eps_c(x, z, a_t)
            cu, ct = math.sqrt(a_s / a_u) / (1 - a_s / a_u), math.sqrt(a_t / a_s) / (1 - a_t / a_s)
            raw = w * (cu * xu + ct * x) + math.sqrt(w) * xi
            row = {'s': s, 'u': u, 'cor_vs_ddim_eta': float((cor - ddim).abs().max())}
            if u == 0:
                oj = L.jump(z, x, a_t, a_s, L.v_st(a_s, a_t), xi)
                row.update({'raw_vs_oj': float((raw - oj).abs().max()), 'cor_vs_oj': float((cor - oj).abs().max())})
            else:
                row['raw_cov_ratio_omega_over_v'] = w / L.v_st(a_s, a_t)
            pt[t] = row
    res['point'] = pt
    ok &= all(r['cor_vs_ddim_eta'] < TOL and r.get('raw_vs_oj', 0) < TOL and r.get('cor_vs_oj', 0) < TOL
              for r in pt.values())
    res['point_degenerate_t2_t4'] = [pt[2]['u'], pt[4]['u']]
    ok &= pt[2]['u'] == 0 and pt[4]['u'] == 0

    # passes per node
    model = Model(diff, clf, 1, 1.0, das_beta(n, plan.GROUPS['das']))
    net = L.Net(diff, clf, 1, counter=model)
    st = chain_states(diff, {t for _, t in PASS_CASES})
    pas = []
    for name, t in PASS_CASES:
        c = parse('bt-' + name)['cfg']
        k, nt, fw, bw = L.effective(c, t)
        x, mu, eps = st[t]
        f0, b0, m0 = net.fwd, net.bwd, model.nfe
        noise = L.TrajNoise(x.shape[0], x.shape[1], 'cuda', 'check', name, t)
        r = L.readings(net, k, nt, x, eps, mu, n - t, noise)
        got = ((net.fwd - f0) / x.shape[0], (net.bwd - b0) / x.shape[0])
        row = {'cfg': name, 't': t, 's': k.get('s'), 'kernel': L.kernel_key(k), 'n_t': nt, 'expected': [fw, bw],
               'measured': list(got), 'model_nfe_per_node': (model.nfe - m0) / x.shape[0],
               'finite': bool(torch.isfinite(r).all())}
        row['ok'] = got == (fw, bw) and row['model_nfe_per_node'] == fw and row['finite']
        if c.get('var') not in L.TAYLOR:
            row['ok'] &= fw == c['B']
        pas.append(row)
    res['passes'] = pas
    ok &= all(r['ok'] for r in pas)
    res['passes_cover'] = {'d_t': sorted({r['t'] - r['s'] for r in pas if r['s']}),
                           's_lower_bound_1': any(r['s'] == 1 and 'r0.' in r['cfg'] for r in pas)}

    # prefix against independent computation
    t = 21
    x, mu, eps = chain_states(diff, {t})[t]
    pre, pre32 = {}, {}
    for name, nb, ns in (('B12-oj-r0.5-e1', 12, 4), ('B12-ode4-r0.5-e1', 9, 5), ('B12-mj2-r0.5-e0.7', 6, 2),
                         ('B12-pb1-r0.5-e1', 6, 2), ('B12-ch', 12, 4)):
        k, _, _, _ = L.effective(parse('bt-' + name)['cfg'], t)
        big = L.readings(net, k, nb, x, eps, mu, n - t, L.TrajNoise(16, x.shape[1], 'cuda', 'prefix', name))
        small = L.readings(net, k, ns, x, eps, mu, n - t, L.TrajNoise(16, x.shape[1], 'cuda', 'prefix', name))
        pre[name] = float((big[:, :ns] - small).abs().max())
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        big = L.readings(net, k, nb, x, eps, mu, n - t, L.TrajNoise(16, x.shape[1], 'cuda', 'prefix', name))
        small = L.readings(net, k, ns, x, eps, mu, n - t, L.TrajNoise(16, x.shape[1], 'cuda', 'prefix', name))
        pre32[name] = float((big[:, :ns] - small).abs().max())
        use_tf32()
    # with TF32 the U-Net output depends on the batch size at the 1e-3 level; in full float32 the prefix of the larger
    # computation must reproduce the smaller one up to float32 rounding
    res['prefix_maxabs_logp_tf32'] = pre
    res['prefix_maxabs_logp_fp32'] = pre32
    ok &= all(v < 1e-3 for v in pre32.values())

    # stopping-rule statistics against the offline (numpy) implementation, n_t = 3, 5, 12
    from bt_select import stop_stats as stop_np
    from btn import stop_stats as stop_t
    sg = torch.Generator().manual_seed(5)
    spl = {}
    for nt in (3, 5, 12):
        rd = torch.randn((1, 64, nt), generator=sg, dtype=torch.float64) - 2
        la = torch.randn((1, 64), generator=sg, dtype=torch.float64)
        lwn = torch.log_softmax(la + 0.6 * rd[..., 0], 1)
        S, N, n1 = stop_t(lwn, la, rd, 0.6)
        Sn, Nn = stop_np(rd[0].numpy(), la[0].numpy(), 0.6, lwn[0].numpy(), list(range(nt // 2)))
        spl[nt] = {'split': [n1, nt - n1], 'S': float(S[0]), 'N': float(N[0]),
                   'maxdiff': max(abs(float(S[0]) - Sn), abs(float(N[0]) - Nn))}
    res['split'] = spl
    ok &= all(v['maxdiff'] < 1e-10 for v in spl.values()) and [v['split'] for v in spl.values()] == [[1, 2], [2, 3], [6, 6]]

    # stopping rule in the sampler: runs never stopped equal the unstopped config bit for bit; stopped runs share the
    # scored events up to the stop and have only plain events after it
    u = plan.unit(1, 'das', 1, plan.K, a.stop_cfg, 0)
    K, R = u['K'], u['R']
    full, stp = run(diff, clf, u, a.stop_cfg), run(diff, clf, u, a.stop_cfg + '-stop')
    rows = []
    for q in range(R):
        sa = stp['stop_at'][q]
        if sa is None:
            rows.append({'run': q, 'stopped': False, 'equal': all(same(per_run(full, q, K), per_run(stp, q, K)).values())})
            continue
        fe, se = full['run_events'][q], stp['run_events'][q]
        k = next(i for i, (t, _) in enumerate(se) if t == sa)
        rows.append({'run': q, 'stopped': True, 'stop_t': sa, 'prefix_equal': fe[:k + 1] == se[:k + 1],
                     'plain_after': all(f == 0 for _, f in se[k + 1:]), 'probes': stp['probes'][q],
                     'probes_ok': stp['probes'][q] == k + 1 == sum(f for _, f in se)})
    res['stop_sampler'] = {'runs': rows, 'nfe_ratio_stop_over_full': stp['nfe'] / full['nfe'],
                           'n_stopped': sum(r['stopped'] for r in rows)}
    ok &= all(r.get('equal', True) and r.get('prefix_equal', True) and r.get('plain_after', True)
              and r.get('probes_ok', True) for r in rows)

    # sampler stream checks
    res['streams'] = {}
    for cfg in a.cfgs.split():
        u = plan.unit(1, 'das', 1, plan.K, cfg, 0)
        K, R = u['K'], u['R']
        base, nos = run(diff, clf, u, 'base'), run(diff, clf, u, f'{cfg}@noscore')
        eq = [same(per_run(base, q, K), per_run(nos, q, K)) for q in range(R)]
        evs = [(e['state'], e['runs']) for e in base['events']] == [(e['state'], e['runs']) for e in nos['events']]
        r1 = {'noscore_equal': all(all(v.values()) for v in eq) and base['nfe'] == nos['nfe'] and evs}
        ref, per = run(diff, clf, u, cfg), run(diff, clf, u, f'{cfg}@perturb0')
        eq = [same(per_run(ref, q, K), per_run(per, q, K)) for q in range(R)]
        r1.update({'perturb_others_equal': all(all(e.values()) for e in eq[1:]), 'perturb_run0_differs':
                   not all(eq[0].values()), 'score_run_events': sum(e['runs'] for e in ref['events'] if e.get('score')),
                   'nfe_ratio': ref['nfe'] / (R * K * n)})
        r1['noscore_unequal'] = {q: [k for k, v in e.items() if not v] for q, e in
                                 enumerate([same(per_run(base, q, K), per_run(nos, q, K)) for q in range(R)])
                                 if not all(e.values())}
        r1['perturb_unequal'] = {q: [k for k, v in e.items() if not v] for q, e in enumerate(eq) if q and not all(e.values())}
        rep = run(diff, clf, u, cfg)
        r1['repeat_equal'] = all(all(same(per_run(ref, q, K), per_run(rep, q, K)).values()) for q in range(R))
        res['streams'][cfg] = r1
        ok &= r1['noscore_equal'] and r1['perturb_others_equal'] and r1['perturb_run0_differs']
    res['ok'] = bool(ok)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'bt_check.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
