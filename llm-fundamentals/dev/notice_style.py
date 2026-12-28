"""F123. Monitor a single learner in a natural stream. Commit a copy only once."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

import teach_residual as job
from teach_residual import read, save, ORDERS, fingerprint, LOG

N, MIXED, CLOCK = 16384, 8192, 64
OFFSETS = {'Early':4052, 'Late':4084, 'Plain':4052}
ARMS = ('Single', 'Permanent', 'Loss', 'Progress')
PROBE = 506
NATURAL = dict(train='a809ba40adb937155928d11f3f5fa4725f07745150ef9cfa0053b602ff3b93fc',
               tests='9c4c70cfe9702aa8fe3ac9522ca193ddbf8f4a72d788fb87ac4d4d2b61c533c4',
               shakespeare='4e899c56e3e3c5be5502c0bdae36f3f97561fa8d31359a06a0bb532071bb3923')


def schedule(name):
    at = OFFSETS[name]
    return (0, at, at+256, at+2048, at+MIXED, N)


def insert(rows, other, position):
    return np.concatenate((other[:position], rows, other[position:]))


def data(base, mix):
    assert job.te.digest((base/'data.json').read_bytes()) == job.shift_text.METADATA
    with np.load(base/'data.npz') as z:
        assert all(job.te.digest(z[k].tobytes()) == v for k,v in read(base/'data.json')['hashes'].items())
        ordinary, prior = z['train'], z['test']
    plan = read(mix/'data.json')
    with np.load(mix/'data.npz') as z:
        assert {k: job.te.digest(z[k].tobytes()) for k in z} == NATURAL == plan['sha256']
        rows, tests, flags = z['train'], z['tests'], z['shakespeare']
    ids = plan['indices']
    assert ids == sorted(set(ids)) and len(ids) == 12288 and ids[0] > 32768
    plain = ordinary[ids]
    assert np.array_equal(plain[~flags], rows[~flags])
    start = ids[-1]+1
    extra = ordinary[start:start+4096]
    assert len(extra) == 4096
    previous = set()
    for block in (ordinary[:32768], prior, tests):
        for item in block:
            previous.update(job.fragments(bytes(item)))
    for block in (extra, plain, rows[flags]):
        for item in block:
            pieces = set(job.fragments(bytes(item)))
            assert previous.isdisjoint(pieces)
            previous.update(pieces)
    result = dict(tests=tests, shakespeare=flags)
    for name, at in OFFSETS.items():
        result[name] = insert(plain if name == 'Plain' else rows, extra, at)
    return result, dict(start=start, end=start+4096,
                        sha256={k:job.te.digest(v.tobytes()) for k,v in result.items()})


def alert(moving, trial, arm):
    """Use only observed rows through this boundary. Moving and trial are in bpc."""
    n = len(moving)
    assert n >= CLOCK and n % CLOCK == 0
    if arm == 'Progress':
        assert trial.shape == (32,)
        return bool((trial-moving[-32:]).mean() > .03)
    assert arm == 'Loss'
    if n < 288:
        return False
    baseline = moving[-288:-32]
    threshold = baseline.mean()+5*baseline.std(ddof=1)*np.sqrt(1/32+1/256)
    return bool(moving[-32:].mean() > threshold)


def promote(learner, snapshot):
    assert len(learner[0]) == len(snapshot) == 1
    addition = job.restore(snapshot, 1)
    for current, new in zip(learner, addition, strict=True):
        current.extend(new)


def bpc(costs):
    return costs[...,32:].mean(axis=-1, dtype=float)/LOG


def run(root, single, order, name, arm, source):
    job.te.configure()
    torch.set_num_threads(1)
    start = single/order/'32768'
    initial = job.load(start/'Most.pt')
    assert fingerprint(initial) == read(start/'state.json')['arms']['Most']['fingerprints']
    learner = job.restore(initial, 2 if arm == 'Permanent' else 1)
    folder = root/order/name/(arm+'.writing')
    folder.mkdir(parents=True)
    with np.load(root/'data.npz') as z:
        train, tests = (torch.tensor(z[k], dtype=torch.long) for k in (name, 'tests'))
    trace = np.full((N,128,2), -1, np.float32)
    trial = np.full((N,128), -1, np.float32)
    writes = np.zeros(N, np.uint8)
    clocks, copies, alerts = {}, {}, {}
    clock = monotonic()
    called = 0 if arm == 'Permanent' else None
    monitor = ('Progress','Loss') if arm == 'Monitor' else (arm,) if arm in ('Progress','Loss') else ()
    standby = deepcopy(learner[0][0]).eval() if monitor else None
    snapshot = None

    for t in range(N+1):
        if t in schedule(name):
            state = job.model_state(*learner)
            clocks[str(t)] = fingerprint(state)
            assert learner[2][0] == initial[0]['step']+t-int(writes[:t].sum())
            torch.save(state, folder/f'{t:05}.pt')
            np.save(folder/f'test_{t:05}.npy', job.probe(learner[0], tests))
            assert clocks[str(t)] == fingerprint(job.model_state(*learner))
            print(order, name, arm, t, 'promoted', called, 'second', int(writes[:t].sum()),
                  round(monotonic()-clock, 1), flush=True)
        if t == N:
            break
        if monitor and called is None and t % CLOCK == 0:
            standby.load_state_dict(learner[0][0].state_dict())
            snapshot = [dict(model=standby.state_dict(), opt=deepcopy(learner[1][0].state_dict()),
                             step=learner[2][0])]
            copies[str(t)] = fingerprint(snapshot)
        if standby is not None and 'Progress' in monitor and t%CLOCK >= 32:
            with torch.no_grad():
                trial[t] = job.predict(standby, train[t:t+1])[0].numpy()
        raw, writes[t] = job.step(learner, train[t], 'Winner' if len(learner[0])==2 else 'Single', None, None)
        trace[t,:,:raw.shape[1]] = raw
        n = t+1
        if monitor and called is None and n % CLOCK == 0:
            moving = bpc(trace[:n,:,0])
            for rule in monitor:
                if alert(moving, bpc(trial[n-32:n]), rule):
                    alerts.setdefault(rule,n)
            if arm in alerts:
                called = n
                torch.save(snapshot, folder/'saved.pt')
                torch.save(job.model_state(*learner), folder/'moving.pt')
                promote(learner,snapshot)
                snapshot = standby = None

    np.savez(folder/'trace.npz', online=trace, checks=trial, updates=writes)
    save(folder/'state.json', dict(order=order, name=name, arm=arm, source=source, torch=str(torch.__version__),
                                  trigger=called, alerts=alerts, copies=copies, fingerprints=clocks))
    folder.rename(root/order/name/arm)


def main(base, single, mix, root):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require assertions and CPU only')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=job.DEV, text=True).strip()
    arrays, info = data(base, mix)
    root.mkdir(parents=True, exist_ok=False)
    np.savez(root/'data.npz', **arrays)
    save(root/'data.json', info)
    print('Verified schedule and separation', info, flush=True)
    with ProcessPoolExecutor(max_workers=18, mp_context=get_context('spawn')) as pool:
        fits = [pool.submit(run, root, single, o, k, a, source)
                for o in ORDERS for k in OFFSETS for a in (('Monitor',) if k == 'Plain' else ARMS)]
        for task in as_completed(fits):
            task.result()


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
