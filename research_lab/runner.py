"""Bounded, serial CPU execution of registered comparisons."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / 'data/research'


def revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def write(path, record):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def execute(command, directory, log, deadline):
    """Terminate the entire process group if the remaining budget expires."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('compute budget exhausted')
    with log.open('x') as stream:
        child = subprocess.Popen(command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            code = child.wait(timeout=remaining)
        except BaseException:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise
    if code:
        raise RuntimeError(f'command exited {code}, see {log}')


def trial(directory, stages, out, seconds):
    """A stage names explicit Make targets and data paths, never shell text."""
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    record = dict(source=revision(), budget_seconds=seconds, status='running',
                  start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), stages=[])
    status = out / 'run.json'
    write(status, record)
    try:
        for name, args in stages:
            command = ['make', *args]
            entry = dict(name=name, command=command, done=False)
            record['stages'].append(entry)
            write(status, record)
            execute(command, directory, out / (name+'.log'), started+seconds)
            entry['done'] = True
        record['status'] = 'verified'
    except BaseException as exc:
        record.update(status='interrupted', error=repr(exc))
        raise
    finally:
        record['seconds'] = round(time.monotonic()-started, 3)
        write(status, record)


def reentry(source, out, seconds):
    """Run both archives, verify each independently and compare all scores."""
    folder = ROOT / 'llm-fundamentals/00142-reentry'
    out = out.absolute()
    stages = []
    for name, old, new in [('first', '001_reopen', '001_reentry'),
                           ('repeat', '002_repeat', '002_repeat')]:
        variables = [f'INPUT={source.absolute() / old}', f'OUT={out / new}']
        stages.extend([(name, ['run', *variables]), (name+'-audit', ['verify', *variables])])
    stages.extend([('compare', ['compare', f'OUT={out}/001_reentry', f'REPEAT={out}/002_repeat']),
                   ('page', ['page', f'OUT={out}/001_reentry'])])
    trial(folder, stages, out, seconds)
    files = sorted(p for p in out.rglob('*') if p.is_file())
    (out / 'results.sha256').write_text(''.join(
        f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n' for p in files))
    return json.loads((out / '001_reentry/summary.json').read_text())
