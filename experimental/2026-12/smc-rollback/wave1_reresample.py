"""Wave-1 evaluation sets with one more equal-weight resampling step, from the stored draws (no new sampling).

A wave-1 set is the concatenation of R blocks of K draws (block q = draws q*K .. (q+1)*K - 1 of run q; the last block
is cut to 1000 - (R-1)K). The variant redraws every block: within a block of size m, m indices uniformly with
replacement, so each run's K draws are treated as a K-particle equal-weight population and resampled once more.
For the controls kp / kpp / kppp (K_run > K terminal particles, K draws) this gives at least as many duplicates per
run as baseline and the moves; on the other configs it measures the duplicate penalty of the extra step alone.
Replicate r of unit u uses a generator seeded by sha256(f'{u}/{r}'). The identity draw (the stored draws) is
evaluated as well and compared with the wave-1 metrics of the unit.
Output: <out>/units/<unit>.json with the wave-1 metrics, the identity metrics and their largest relative difference,
every replicate and the replicate mean; written atomically, existing files skipped.
Usage: python wave1_reresample.py --src <wave-1 run dir> [--src-alt <smoke run dir>] --out <dir> [--cfgs ...]
       [--units name ...] [--reps 5] <evaluator args as wave1_run.py>
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from wave1_eval import Evaluator

CFGS = ('kp', 'kpp', 'kppp', 'base', 'mh', 'multichild')


def rep_draw(inv, K, name, r):
    g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f'{name}/{r}'.encode()).digest()[:8], 'little') >> 1)
    out = []
    for s in range(0, len(inv), K):
        b = inv[s:s + K]
        out.append(b[torch.randint(len(b), (len(b),), generator=g)])
    return torch.cat(out)


def end_path(name, src, alt):
    p = src / 'ends' / f'{name}.pt'
    if p.exists():
        return p
    if alt is None:
        raise FileNotFoundError(p)
    a, b = json.loads((src / 'units' / f'{name}.json').read_text()), json.loads((alt / 'units' / f'{name}.json').read_text())
    if a['metrics'] != b['metrics']:
        raise ValueError(f'{name}: metrics of {alt} differ from {src}')
    return alt / 'ends' / f'{name}.pt'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--src-alt', default=None, help='run dir holding the ends missing from --src')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cfgs', nargs='+', default=list(CFGS))
    ap.add_argument('--units', nargs='*', default=None)
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--heldout-model', default='ahsanjavid/convnext-tiny-finetuned-cifar10')
    ap.add_argument('--clip-model', default='openai/clip-vit-large-patch14-336')
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    alt = Path(args.src_alt) if args.src_alt else None
    (out / 'units').mkdir(parents=True, exist_ok=True)
    names = args.units or sorted(p.stem for p in (src / 'units').glob('*.json'))
    todo = []
    for n in names:
        w = json.loads((src / 'units' / f'{n}.json').read_text())
        if w['unit']['cfg'] in args.cfgs and not (out / 'units' / f'{n}.json').exists():
            todo.append(w)
    print(json.dumps({'todo': len(todo), 'commit': os.popen('git rev-parse HEAD').read().strip()}), flush=True)
    ev = Evaluator(args)
    ev.load_refs(torch.load(src / 'refs.pt', map_location='cpu', weights_only=False))
    for w in todo:
        t0 = time.time()
        u, name = w['unit'], w['unit']['name']
        p = end_path(name, src, alt)
        e = torch.load(p, map_location='cpu', weights_only=False)
        assert e['unit'] == u and len(e['inv']) == 1000
        atom = ev.atom_outputs(e['imgs'])
        ident = ev.set_metrics(u['cls'], atom, e['inv'], e['lr'])
        dev = {k: abs(ident[k] - v) / max(abs(v), 1e-6) for k, v in w['metrics'].items() if k in ident}
        reps = [ev.set_metrics(u['cls'], atom, rep_draw(e['inv'], u['K'], name, r), e['lr']) for r in range(args.reps)]
        mean = {k: sum(r[k] for r in reps) / len(reps) for k in reps[0]}
        res = {'unit': u, 'K_run': w['K_run'], 'end': str(p), 'commit': os.popen('git rev-parse HEAD').read().strip(),
               'job': os.environ.get('SLURM_JOB_ID'), 'reps_n': args.reps, 'orig': w['metrics'], 'identity': ident,
               'identity_max_rel_dev': max(dev.values()), 'identity_rel_dev': dev, 'reps': reps, 'mean': mean}
        tmp = out / 'units' / f'.{name}.json.{os.getpid()}.tmp'
        tmp.write_text(json.dumps(res, indent=1))
        os.replace(tmp, out / 'units' / f'{name}.json')
        print(json.dumps({'unit': name, 'id_dev': f"{res['identity_max_rel_dev']:.1e}", 'distinct': ident['distinct'],
                          'distinct_rep': mean['distinct'], 'fid': round(ident['fid_real'], 2), 'fid_rep': round(mean['fid_real'], 2),
                          'kid_pi': round(ident['kid_pi'], 3), 'kid_rep': round(mean['kid_pi'], 3),
                          't': round(time.time() - t0, 1)}), flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
