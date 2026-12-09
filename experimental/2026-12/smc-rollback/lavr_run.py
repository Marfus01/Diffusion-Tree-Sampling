"""Work-queue worker of lookahead 降方差 stages 1-3 (lavr_plan.py): every evaluation set is one unit with its own
result file, claimed and written as wave1_run.py.

The unit list grows with the stages: when every stage-1 unit is done or has failed, the first worker to take the
lock writes stage2.json (lavr_plan.select_stage2) and the stage-2 units appear; likewise stage3.json after stage 2.
kpA waits for the stage-3 configs of its cell. A worker exits when nothing is left, or takes no new unit after
--stop-after hours.
Per unit: units/<unit>.json (metrics, re-resampled metrics, NFE, diagnostics), ends/<unit>.pt as wave1_run.py.
Re-resampling (wave1_reresample.py): each run's K draws are drawn again uniformly, REPS replicates, mean metrics.
--plan names the unit-plan module (units, deps, K_run, seed_key, GROUPS, N_STEPS, select_stage2/3, optional smoke);
default lavr_plan. Samplers and config names from orr.py (rr and lavr configs included, base and kp unchanged), or from
oan.py (per-run streams for every config) when the plan sets SAMPLER = 'oan', or from btn.py (bridge scores at every
ESS event, oan.py's streams) when it sets SAMPLER = 'btn'.
A plan with STAGED = False has a fixed unit list and no stage selections.
Usage: python lavr_run.py --root <run dir> [--plan lavr_plan] [--only smoke] <L2 model args>
       --data-path <torchvision root> --pool-run <S1-run root> [--stop-after 9.5]
"""
import argparse
import importlib
import json
import os
import threading
import time
import traceback
from pathlib import Path

import torch

import btn
import lavr_plan as plan
import oan
import orr
from metrics_eval import to_u8
from rollback_diag import Classifier, TFGDiffusion, use_tf32
from schedule_diag import das_beta
from wave1 import Model
from wave1_eval import Evaluator
from wave1_reresample import rep_draw
from wave1_run import atomic_write, heartbeat

STALE_S = 600
REPS = 5


class Queue:
    def __init__(self, root, job, only):
        self.root, self.job, self.only = root, job, only
        for d in ('units', 'ends', 'claims', 'errors', 'logs'):
            (root / d).mkdir(parents=True, exist_ok=True)
        self.refresh()

    def refresh(self):
        us = plan.units(self.root)
        if self.only == 'smoke':
            if hasattr(plan, 'smoke'):
                us = plan.smoke(us)
            else:
                us = [u for u in us if u['stage'] == 1 and u['seed'] == 0 and u['cls'] == 3 and u['K'] == 16]
        self.units = us

    def done(self, u):
        return (self.root / 'units' / f'{u}.json').exists()

    def failed(self, u):
        return (self.root / 'errors' / f'{u}.{self.job}.txt').exists()

    def failed_any(self, u):
        return any((self.root / 'errors').glob(f'{u}.*.txt'))

    def claim_path(self, u):
        return self.root / 'claims' / f'{u}.{self.job}'

    def try_claim(self, u):
        p = self.claim_path(u)
        if p.exists():
            if time.time() - p.stat().st_mtime < STALE_S:
                return False
            p.unlink(missing_ok=True)
        try:
            os.close(os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return False
        return True

    def claimed_by_other(self, name):
        for p in (self.root / 'claims').glob(f'{name}.*'):
            if time.time() - p.stat().st_mtime < STALE_S:
                return True
        return False

    def pick(self):
        waiting = False
        for u in self.units:
            name = u['name']
            if self.done(name) or self.failed(name):
                continue
            if self.claimed_by_other(name):
                waiting = True
                continue
            deps = plan.deps(u, self.units)
            if deps:
                if any(self.failed(d) for d in deps):
                    continue
                if not all(self.done(d) for d in deps):
                    waiting = True
                    continue
            if self.try_claim(name):
                return u, waiting
        return None, waiting

    def stage_finished(self, stage):
        us = [u for u in self.units if u['stage'] == stage]
        return bool(us) and all(self.done(u['name']) or self.failed_any(u['name']) for u in us)

    def advance(self):
        """Write the next stage selection when its predecessor is finished; True if a new stage appeared."""
        if self.only == 'smoke' or not getattr(plan, 'STAGED', True):
            return False
        n_before = len(self.units)
        self.refresh()
        if len(self.units) > n_before:
            return True
        for stage, fname, fn in ((1, 'stage2.json', plan.select_stage2), (2, 'stage3.json', plan.select_stage3)):
            path = self.root / fname
            if path.exists() or not self.stage_finished(stage):
                continue
            lock = self.root / f'{fname}.lock'
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                while not path.exists():
                    time.sleep(10)
                self.refresh()
                return True
            sel = fn(self.root)
            atomic_write(path, sel, 'json')
            print(json.dumps({'selection': fname, 'value': sel}), flush=True)
            self.refresh()
            return True
        return False


class Runner:
    def __init__(self, args):
        self.args = args
        use_tf32()
        self.diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, 'cuda')
        self.clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, 'cuda')
        self.ev = Evaluator(args)
        self.commit = os.popen('git rev-parse HEAD').read().strip()

    def refs(self, root):
        self.ev.load_refs(torch.load(root / 'refs.pt', map_location='cpu', weights_only=False))

    def run_unit(self, u, root, units):
        a = self.args
        K_run, align = plan.K_run(u, units, root)
        mod = {'oan': oan, 'btn': btn}.get(getattr(plan, 'SAMPLER', 'orr'), orr)
        spec = mod.parse(u['cfg'])
        model = Model(self.diff, self.clf, u['cls'], a.lam, das_beta(self.diff.n_steps, plan.GROUPS[u['group']]))
        sampler = {oan: oan.OASampler, btn: btn.BTSampler}.get(mod, orr.ORSampler)
        smp = sampler(model, spec, u['R'], K_run, plan.seed_key(u), u['K'], pilot_bf16=a.pilot_bf16)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        out = smp.run()
        torch.cuda.synchronize()
        t_sample = time.time() - t0
        draws = out['draws'].to(out['x0'].device)
        atoms, inv = torch.unique(draws, return_inverse=True)
        imgs = to_u8(out['x0'][atoms].view(-1, *self.diff.shape)).cpu()
        lr_atoms = out['lr'][atoms].cpu()
        atomic_write(root / 'ends' / f"{u['name']}.pt",
                     {'imgs': imgs, 'inv': inv.cpu(), 'lr': lr_atoms, 'atoms': atoms.cpu(),
                      'log_w': out['log_w'].float().cpu(), 'unit': u, 'K_run': K_run}, 'pt')
        t1 = time.time()
        atom = self.ev.atom_outputs(imgs)
        met = self.ev.set_metrics(u['cls'], atom, inv.cpu(), lr_atoms)
        reps = [self.ev.set_metrics(u['cls'], atom, rep_draw(inv.cpu(), u['K'], u['name'], r), lr_atoms)
                for r in range(REPS)]
        met_rr = {k: sum(r[k] for r in reps) / REPS for k in reps[0]}
        t_eval = time.time() - t1
        nf = {str(k): sum(v) / len(v) for k, v in out['n_fam'].items()}
        res = {'unit': u, 'spec': spec, 'K_run': K_run, 'align': align, 'commit': self.commit,
               'pilot_bf16': a.pilot_bf16,
               'job': os.environ.get('SLURM_JOB_ID'), 'host': os.uname().nodename, 'nfe_total': model.nfe,
               'nfe_per_run': model.nfe / u['R'], 'nfe_per_run_ratio_base': model.nfe / u['R'] / (plan.N_STEPS * u['K']),
               'clf_calls_total': model.clf_calls, 'seconds_sample': t_sample, 'seconds_eval': t_eval,
               'gpu_mem_peak_gb': torch.cuda.max_memory_allocated() / 2 ** 30,
               'ess_final_mean': sum(out['ess']) / len(out['ess']),
               'ess_final_frac_mean': sum(out['ess']) / len(out['ess']) / K_run,
               'n_fam_mean': nf, 'n_resample_mean': sum(out['n_resample']) / len(out['n_resample']),
               'metrics': met, 'metrics_rr': met_rr, 'moves': mod.summary(out['events']), 'events': out['events'],
               'ess_final_runs': out['ess'], 'n_fam_runs': {str(k): v for k, v in out['n_fam'].items()},
               'n_resample_runs': out['n_resample'], 'stop_at': out.get('stop_at'), 'probes_runs': out.get('probes'),
               'run_events': out.get('run_events'),
               'bwd_total': out.get('bwd', 0)}
        atomic_write(root / 'units' / f"{u['name']}.json", res, 'json')
        return res


def main():
    global plan
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--plan', default='lavr_plan')
    ap.add_argument('--only', default='all', choices=('all', 'smoke'))
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, default=plan.N_STEPS)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--heldout-model', default='ahsanjavid/convnext-tiny-finetuned-cifar10')
    ap.add_argument('--clip-model', default='openai/clip-vit-large-patch14-336')
    ap.add_argument('--data-path', required=True)
    ap.add_argument('--pool-run', required=True)
    ap.add_argument('--stop-after', type=float, default=9.5, help='hours after which no new unit is taken')
    ap.add_argument('--pilot-bf16', action='store_true', help='pilot U-Net passes under bf16 autocast')
    args = ap.parse_args()
    plan = importlib.import_module(args.plan)
    root = Path(args.root)
    job = os.environ.get('SLURM_ARRAY_JOB_ID') or os.environ.get('SLURM_JOB_ID') or 'local'
    q = Queue(root, job, args.only)
    runner = Runner(args)
    runner.refs(root)
    cur, stop = [None], threading.Event()
    threading.Thread(target=heartbeat, args=(cur, stop), daemon=True).start()
    t_start = time.time()
    while time.time() - t_start < args.stop_after * 3600:
        u, waiting = q.pick()
        if u is None:
            if q.advance():
                continue
            if not waiting:
                break
            time.sleep(30)
            continue
        cur[0] = q.claim_path(u['name'])
        t0 = time.time()
        try:
            res = runner.run_unit(u, root, q.units)
            m, mv = res['metrics'], res['moves']
            print(json.dumps({'unit': u['name'], 'K_run': res['K_run'], 'nfe_ratio': round(res['nfe_per_run_ratio_base'], 3),
                              'kid_pi': round(m['kid_pi'], 3), 'cmmd_pi': round(m['cmmd_pi'], 4),
                              'fid_real': round(m['fid_real'], 2), 'ess': round(res['ess_final_mean'], 1),
                              'n_res': res['n_resample_mean'], 't_sample': round(res['seconds_sample'], 1),
                              't_eval': round(res['seconds_eval'], 1),
                              **{k: round(v, 4) for k, v in mv.items() if isinstance(v, float)}}), flush=True)
        except Exception:
            tb = traceback.format_exc()
            print(f"FAILED {u['name']}\n{tb}", flush=True)
            (root / 'errors' / f"{u['name']}.{job}.txt").write_text(tb)
            torch.cuda.empty_cache()
        finally:
            cur[0] = None
            q.claim_path(u['name']).unlink(missing_ok=True)
        print(f"# {u['name']} {time.time() - t0:.1f}s, worker elapsed {(time.time() - t_start) / 3600:.2f}h", flush=True)
    stop.set()
    print('worker done', flush=True)


if __name__ == '__main__':
    main()
