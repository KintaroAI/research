"""F127. Preserve F125 texts and source order while ramping up Shakespeare."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from rolling_loss import job, prev, N, MIXED, ORDERS, CLOCK, read, save, fingerprint, schedule, check, due

OFFSET = 4068
STOP = OFFSET+MIXED
TIMES = schedule('Fresh')
ARMS = ('Single', 'Permanent', 'Rolling')
SEED = 1272701
COUNTS = (32, 96, 160, 224, 288, 352, 416, 480)
METADATA = '548939f540389ec9fb44a844cfb3f6c2ad6b5bce9186f4ec8ecd71202ab576b7'
SUMMARY = '36e03e44c39f30728e70a33be7946b9be3fd114faa8042c20959e1c85029f492'


def labels():
    rng = np.random.default_rng(SEED)
    out = np.zeros(MIXED+4096, bool)
    for block, n in enumerate(COUNTS):
        out[1024*block+rng.permutation(1024)[:n]] = True
    return out


def interleave(rows, old, new):
    """Stable subsequences. Return a new array without modifying any source row."""
    assert len(rows) == N and old.shape == new.shape == (12288,)
    assert old.dtype == new.dtype == bool and not old[MIXED:].any() and not new[MIXED:].any()
    assert new.sum() == old.sum() == 2048
    out = rows.copy()
    for value in (False, True):
        to = np.flatnonzero(new[:MIXED] == value)
        source = np.flatnonzero(old[:MIXED] == value)
        out[OFFSET+to] = rows[OFFSET+source]
    return out


def data(prior):
    assert sha256((prior/'data.json').read_bytes()).hexdigest() == METADATA
    assert sha256((prior/'summary.json').read_bytes()).hexdigest() == SUMMARY
    with np.load(prior/'data.npz') as z:
        assert {k: job.te.digest(z[k].tobytes()) for k in z} == read(prior/'data.json')['sha256']
        new = labels()
        rows = {name: interleave(z[key], z['fresh_labels'], new)
                for name, key in [('Gradual', 'Fresh'), ('Control', 'Control')]}
        different = np.flatnonzero(np.any(rows['Gradual'] != rows['Control'], axis=1))
        np.testing.assert_array_equal(different, OFFSET+np.flatnonzero(new))
        return dict(**rows, tests=z['tests'], labels=new)


def run(prior, root, order, name, arm, source):
    """Copy F125's single promotion protocol, with the same inactive plain monitor."""
    job.te.configure()
    torch.set_num_threads(1)
    origin = prior/order/'Fresh'/'Single'
    start = job.load(origin/'00000.pt')
    assert fingerprint(start) == read(origin/'state.json')['fingerprints']['0']
    learner = job.restore(start, 2 if arm == 'Permanent' else 1)
    folder = root/order/name/(arm+'.writing')
    folder.mkdir(parents=True)
    with np.load(root/'data.npz') as z:
        passages, tests = (torch.tensor(z[key], dtype=torch.long) for key in (name, 'tests'))
    online = np.full((N, 128, 2), -1, np.float32)
    writes = np.zeros(N, np.uint8)
    history = np.empty(N)
    marks, alarms, copies = {}, {}, {}
    checks = 0
    trigger = 0 if arm == 'Permanent' else None
    rules = ('Loss', 'Rolling') if arm == 'Monitor' else ('Rolling',) if arm == 'Rolling' else ()
    start_time = monotonic()
    for i in range(N+1):
        if i in TIMES:
            state = job.model_state(*learner)
            marks[str(i)] = fingerprint(state)
            assert learner[2][0] == start[0]['step']+i-int(writes[:i].sum())
            torch.save(state, folder/f'{i:05}.pt')
            np.save(folder/f'test_{i:05}.npy', job.probe(learner[0], tests))
            assert marks[str(i)] == fingerprint(job.model_state(*learner))
            print(order, name, arm, i, 'trigger', trigger, 'second', int(writes[:i].sum()),
                  'seconds', round(monotonic()-start_time, 2), flush=True)
        if i == N:
            break
        if rules and trigger is None and i % CLOCK == 0:
            snapshot = deepcopy(job.model_state(*learner))
            copies[str(i)] = fingerprint(snapshot)
        policy = 'Single' if trigger is None else 'Winner'
        raw, writes[i] = job.step(learner, passages[i], policy, None, None)
        online[i, :, :raw.shape[-1]] = raw
        if rules and trigger is None:
            history[i] = prev.bpc(raw[:, 0])
            n = i+1
            for rule in rules:
                if due(n, rule):
                    checks += 1
                    if check(history[:n]):
                        alarms.setdefault(rule, n)
            if arm == 'Rolling' and 'Rolling' in alarms:
                trigger = n
                torch.save(snapshot, folder/'saved.pt')
                torch.save(job.model_state(*learner), folder/'moving.pt')
                prev.promote(learner, snapshot)
                snapshot = None
    np.savez(folder/'trace.npz', online=online, updates=writes)
    save(folder/'state.json', dict(order=order, name=name, arm=arm, trigger=trigger, alerts=alarms,
         checks=checks, copies=copies, fingerprints=marks, source=source, torch=str(torch.__version__)))
    folder.rename(root/order/name/arm)


def main(prior, root):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Use CPU and assertions')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=job.DEV, text=True).strip()
    rows = data(prior)
    root.mkdir(parents=True, exist_ok=False)
    np.savez(root/'data.npz', **rows)
    save(root/'data.json', dict(seed=SEED, sha256={k: job.te.digest(x.tobytes()) for k, x in rows.items()}))
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context('spawn')) as pool:
        tasks = [pool.submit(run, prior, root, order, name, arm, source) for order in ORDERS
                 for name in ('Gradual', 'Control') for arm in (ARMS if name == 'Gradual' else ('Monitor',))]
        for task in as_completed(tasks):
            task.result()


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
