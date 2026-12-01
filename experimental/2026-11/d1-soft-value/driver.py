"""Runs the plan.py phases in dependency order from the n46 login node (light polling only).

A phase is submitted as one array job once every phase it depends on has completed and the user's
queued + running tasks leave room under the per-user submit limit (MaxSubmitJobs = 16 on n46, shared
with the user's other projects). Failed tasks of a phase are resubmitted once; a phase that fails
again blocks its dependents. State goes to <root>/driver_state.json, events to <root>/driver.log.

Restarting on an existing root resumes from driver_state.json.
Usage (from this directory): setsid nohup python -B driver.py <root> > <root>/driver.out 2>&1 &
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PHASES = [  # name, dependencies, time limit
    ('l2-gen1', [], '00:40:00'), ('l3-gen1', [], '01:30:00'),
    ('l2-gen2', ['l2-gen1'], '00:40:00'), ('l2-eval', ['l2-gen2'], '01:20:00'),
    ('l2-analyze', ['l2-eval'], '00:20:00'), ('l2-down', ['l2-analyze'], '01:00:00'),
    ('l2-down-eval', ['l2-down'], '00:40:00'), ('l3-eval1', ['l3-gen1'], '01:00:00'),
    ('l3-gen2', ['l2-analyze', 'l3-eval1'], '01:30:00'), ('l3-eval2', ['l3-gen2'], '01:00:00'),
    ('l3-analyze2', ['l3-eval2'], '00:20:00'),
]
LIMIT = int(os.environ.get('D1_SUBMIT_LIMIT', 16))
POLL = int(os.environ.get('D1_POLL', 120))
RUNNING = ('PENDING', 'RUNNING', 'REQUEUED', 'COMPLETING', 'CONFIGURING', 'SUSPENDED', 'RESIZING')


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def queued():
    return len([l for l in sh('squeue', '-u', os.environ['USER'], '-h', '-r', '-o', '%i').split() if l])


def task_states(attempts):
    """index -> state in the latest attempt covering it (attempts: [[job id, indices], ...]);
    an index whose latest attempt has no individual sacct record yet is pending."""
    seen = {}
    for line in sh('sacct', '-n', '-P', '-X', '-j', ','.join(a[0] for a in attempts), '-o', 'JobID,State').splitlines():
        jid, state = line.split('|')[:2]
        if '_' in jid and '[' not in jid:
            seen[(jid.split('_')[0], int(jid.split('_')[1]))] = state.split()[0]
    latest = {i: jid for jid, idx in attempts for i in idx}
    return {i: seen.get((jid, i), 'PENDING') for i, jid in latest.items()}


def main():
    root = Path(sys.argv[1])
    (root / 'logs').mkdir(parents=True, exist_ok=True)
    log = open(root / 'driver.log', 'a', buffering=1)

    def say(msg):
        log.write(f'{time.strftime("%F %T")} {msg}\n')
    st = {p: {'status': 'wait', 'jobs': [], 'tries': 0, 'n': None} for p, _, _ in PHASES}
    if (root / 'driver_state.json').exists():                    # restart: continue from the saved state
        st.update(json.loads((root / 'driver_state.json').read_text()))
    say(f'start, commit {sh("git", "rev-parse", "HEAD").strip()}, limit {LIMIT}, '
        f'resumed {[p for p, s in st.items() if s["status"] != "wait"]}')
    while True:
        for p, deps, tlim in PHASES:
            s = st[p]
            if s['status'] == 'wait':
                if any(st[d]['status'] in ('failed', 'blocked') for d in deps):
                    s['status'] = 'blocked'
                    say(f'{p} blocked')
                elif all(st[d]['status'] == 'done' for d in deps):
                    n = int(sh('python', '-B', 'plan.py', '--root', str(root), '--phase', p, '--count'))
                    if queued() + n <= LIMIT and submit(root, p, tlim, list(range(n)), s, say):
                        s['n'], s['status'] = n, 'submitted'
            elif s['status'] == 'submitted':
                ts = task_states(s['jobs'])
                if len(ts) < s['n'] or any(v in RUNNING for v in ts.values()):
                    continue
                failed = [i for i, v in ts.items() if v != 'COMPLETED']
                if not failed:
                    s['status'] = 'done'
                    say(f'{p} done')
                elif s['tries'] < 1:
                    if queued() + len(failed) <= LIMIT:
                        say(f'{p} tasks {failed} failed ({[ts[i] for i in failed]}), retrying')
                        if submit(root, p, tlim, failed, s, say):
                            s['tries'] += 1
                else:
                    s['status'] = 'failed'
                    say(f'{p} failed again on tasks {failed}')
        (root / 'driver_state.json').write_text(json.dumps(st, indent=1))
        if all(s['status'] in ('done', 'failed', 'blocked') for s in st.values()):
            say('finished: ' + ', '.join(f'{p}={s["status"]}' for p, s in st.items()))
            return
        time.sleep(POLL)


def submit(root, phase, tlim, indices, s, say):
    jid = sh('sbatch', '--parsable', f'--array={",".join(map(str, indices))}', f'--time={tlim}',
             f'--export=ALL,ROOT={root},PHASE={phase}', '-J', f'd1-{phase}',
             '-o', f'{root}/logs/%x-%A_%a.out', 'run_phase.sbatch').strip()
    if not jid.isdigit():
        say(f'{phase} submission failed: {jid!r}')
        return False
    s['jobs'].append([jid, indices])
    say(f'{phase} submitted job {jid} tasks {indices}')
    return True


if __name__ == '__main__':
    main()
