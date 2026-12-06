"""Work-queue worker of wave 1: every evaluation set (group x class x K x config x seed) is one unit with its own
result file, written atomically (temporary file, then rename); units whose result exists are skipped.

Workers of one Slurm job (array tasks) share the run directory: a unit is claimed by creating
claims/<unit>.<job> exclusively; the claim is touched every minute while the unit runs and a claim older than
STALE_S is taken over. A unit that raises is recorded in errors/<unit>.<job>.txt and not retried by the same job;
a resubmitted job (new job id) retries it. kp / kpp / kppp wait for all seeds of the units their K is aligned to
(wave1_plan.ALIGN) and are skipped when one of those failed in this job. A worker takes no new unit after
--stop-after hours.
Files per unit: units/<unit>.json (metrics, NFE, diagnostics), ends/<unit>.pt (the drawn atoms as uint8 images,
their potentials, the draws as atom indices, terminal log-weights per run).
Usage: python wave1_run.py --root <run dir> [--only smoke] <L2 model args> --data-path <torchvision root>
       --pool-run <S1-run root> [--stop-after 4.75]
"""
import argparse
import json
import os
import threading
import time
import traceback
from pathlib import Path

import torch

import wave1_plan as plan
from rollback_diag import Classifier, TFGDiffusion, use_tf32
from schedule_diag import das_beta
from wave1 import Model, Sampler
from wave1_eval import Evaluator
from metrics_eval import to_u8

STALE_S = 600


def atomic_write(path, data, kind):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    if kind == 'json':
        tmp.write_text(json.dumps(data, indent=1))
    else:
        torch.save(data, tmp)
    os.replace(tmp, path)


class Queue:
    def __init__(self, root, job, units):
        self.root, self.job, self.units = root, job, units
        for d in ('units', 'ends', 'claims', 'errors', 'logs'):
            (root / d).mkdir(parents=True, exist_ok=True)

    def done(self, u):
        return (self.root / 'units' / f'{u}.json').exists()

    def failed(self, u):
        return (self.root / 'errors' / f'{u}.{self.job}.txt').exists()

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

    def pick(self):
        """(unit, waiting): the first claimable unit whose dependencies are done."""
        waiting = False
        for u in self.units:
            name = u['name']
            if self.done(name) or self.failed(name):
                continue
            p = self.claim_path(name)
            if p.exists() and time.time() - p.stat().st_mtime < STALE_S:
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


class Runner:
    def __init__(self, args):
        self.args = args
        use_tf32()
        self.diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, 'cuda')
        self.clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, 'cuda')
        self.ev = Evaluator(args)
        self.commit = os.popen('git rev-parse HEAD').read().strip()

    def refs(self, root):
        path = root / 'refs.pt'
        lock = root / 'refs.lock'
        if not path.exists():
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                atomic_write(path, self.ev.build_refs(self.args.pool_run, self.args.data_path, plan.CLASSES), 'pt')
            except FileExistsError:
                while not path.exists():
                    time.sleep(10)
        self.ev.load_refs(torch.load(path, map_location='cpu', weights_only=False))

    def run_unit(self, u, root, units):
        a = self.args
        K_run, align = plan.aligned_K(u, units, root)
        model = Model(self.diff, self.clf, u['cls'], a.lam, das_beta(self.diff.n_steps, plan.GROUPS[u['group']]))
        smp = Sampler(model, u['cfg'], u['R'], K_run, plan.seed_key(u), u['K'])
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
        met = self.ev(u['cls'], imgs, inv.cpu(), lr_atoms, check_scipy=a.check_scipy)
        t_eval = time.time() - t1
        nf = {str(k): sum(v) / len(v) for k, v in out['n_fam'].items()}
        res = {'unit': u, 'K_run': K_run, 'align': align, 'commit': self.commit, 'job': os.environ.get('SLURM_JOB_ID'),
               'host': os.uname().nodename, 'nfe_total': model.nfe, 'nfe_per_run': model.nfe / u['R'],
               'nfe_per_run_ratio_base': model.nfe / u['R'] / (plan.N_STEPS * u['K']),
               'clf_calls_total': model.clf_calls, 'seconds_sample': t_sample, 'seconds_eval': t_eval,
               'gpu_mem_peak_gb': torch.cuda.max_memory_allocated() / 2 ** 30,
               'ess_final_mean': sum(out['ess']) / len(out['ess']), 'ess_final_frac_mean': sum(out['ess']) / len(out['ess']) / K_run,
               'n_fam_mean': nf, 'n_resample_mean': sum(out['n_resample']) / len(out['n_resample']),
               'metrics': met, 'moves': plan.move_summary(out['events']), 'events': out['events'],
               'ess_final_runs': out['ess'], 'n_fam_runs': {str(k): v for k, v in out['n_fam'].items()}}
        atomic_write(root / 'units' / f"{u['name']}.json", res, 'json')
        return res


def heartbeat(path_ref, stop):
    while not stop.wait(60):
        p = path_ref[0]
        if p is not None and p.exists():
            os.utime(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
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
    ap.add_argument('--stop-after', type=float, default=4.75, help='hours after which no new unit is taken')
    ap.add_argument('--check-scipy', action='store_true', help='also the scipy FID, for the smoke test')
    args = ap.parse_args()
    root = Path(args.root)
    job = os.environ.get('SLURM_ARRAY_JOB_ID') or os.environ.get('SLURM_JOB_ID') or 'local'
    units = plan.units(args.only)
    q = Queue(root, job, units)
    runner = Runner(args)
    runner.refs(root)
    cur, stop = [None], threading.Event()
    threading.Thread(target=heartbeat, args=(cur, stop), daemon=True).start()
    t_start = time.time()
    while time.time() - t_start < args.stop_after * 3600:
        u, waiting = q.pick()
        if u is None:
            if not waiting:
                break
            time.sleep(30)
            continue
        cur[0] = q.claim_path(u['name'])
        t0 = time.time()
        try:
            res = runner.run_unit(u, root, units)
            m = res['metrics']
            print(json.dumps({'unit': u['name'], 'K_run': res['K_run'], 'nfe_ratio': round(res['nfe_per_run_ratio_base'], 3),
                              'kid_pi': round(m['kid_pi'], 3), 'cmmd_pi': round(m['cmmd_pi'], 4), 'fid_real': round(m['fid_real'], 2),
                              'ess': round(res['ess_final_mean'], 1), 'n_res': res['n_resample_mean'],
                              't_sample': round(res['seconds_sample'], 1), 't_eval': round(res['seconds_eval'], 1),
                              **({'fid_scipy': round(m['fid_real_scipy'], 3)} if 'fid_real_scipy' in m else {}),
                              **{k: round(v, 4) for k, v in res['moves'].items() if isinstance(v, float)}}), flush=True)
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
