"""F139 and F140. Resume both readers. Forecast with selective access, learn exactly as F135."""
import json
import math
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import torch

from agreement_stream import Cache
from rolling_loss import fingerprint, job, read, save
from rouse import calibrate

N = 96
METHODS = ('Always', 'Prefix', 'Invite')
LOG = math.log(2)
PIN = '71d80210bd1c8de99f50b4fa46f6e6ac4c86b40162ca66a383c2df760e6150fc'


def restore_pair(saved, expected):
    """The old copier intentionally duplicates index zero. Give it one reader at a time."""
    assert len(saved) == 2 and fingerprint(saved) == expected
    parts = [job.restore([reader], 1) for reader in saved]
    pair = tuple([a[0], b[0]] for a, b in zip(*parts, strict=True))
    assert fingerprint(job.model_state(*pair)) == expected
    return pair


def opening(live, trial, second=False):
    path = live/f'{trial:02}'/f'0{2+trial%2}'/'Fresh'/'Twice'
    state = job.load(path/'16384.pt')
    stamp = read(path/'state.json')['fingerprints']['16384']
    with np.load(path/'trace.npz') as z:
        history = z['online'][-1024:]
        rule = calibrate(z['updates'][-1024:], history[:, :32])
        if second:
            rule['late_cutoff'] = calibrate(z['updates'][-1024:], history[:, 32:64])['cutoff']
    return state, stamp, rule


def prefix(net, row):
    cache = Cache(net)
    logp = cache.predict(row[:32])
    nats = -logp.gather(1, row[1:33, None]).sum(dtype=torch.float64).item()
    return cache, nats


@torch.inference_mode()
def forecast(nets, row, busy, cutoff, method, late_cutoff=None):
    """Observed prefix, then one character at a time. No unrequested lookups."""
    assert method in METHODS or (method == 'Second' and late_cutoff is not None)
    caches, costs = [None]*2, [None]*2
    caches[busy], costs[busy] = prefix(nets[busy], row)
    use_two = method in ('Always','Prefix') or costs[busy] > cutoff * (32*LOG)
    prefixes = 1+int(use_two)
    if use_two:
        other = 1-busy
        caches[other], costs[other] = prefix(nets[other], row)
        lead = int(costs[1] < costs[0])
        active = lead if method == 'Prefix' else 2
    else:
        active = busy
    if active != 2:
        caches[1-active] = None
    emitted = np.empty(96, dtype=np.float32)
    left = right = 0.
    shared = 0
    for j in range(96):
        # A delayed invitation can only change targets 65 and later.
        if j == 32 and method == 'Second' and not use_two:
            recent = emitted[:32].sum(dtype=float)
            if recent > late_cutoff * (32*LOG):
                other = 1-busy
                caches[other] = Cache(nets[other])
                logp = caches[other].predict(row[:64])
                costs[other] = -logp[32:].gather(1, row[33:65, None]).sum(dtype=torch.float64).item()
                costs[busy] = recent
                lead = int(costs[1] < costs[0])
                active = 2
                prefixes = 3  # 32 busy plus 64 quiet prefix targets
                # Both log weights are still zero. Keep the original emissions.
        pos = j+32
        token = row[pos:pos+1]
        if active == 2:
            a = caches[0].predict(token)[0]
            b = caches[1].predict(token)[0]
            # Normalize the log weights before adding the next log probabilities.
            base = np.logaddexp(left, right)
            prediction = torch.logaddexp(a + (left-base), b + (right-base))
        else:
            prediction = caches[active].predict(token)[0]
        target = int(row[pos+1])
        emitted[j] = -prediction[target].item()
        if active == 2:
            shared += 1
            left += a[target].item()
            right += b[target].item()
            if method in ('Invite','Second') and j < 95 and (right-left if lead else left-right) >= 8*LOG:
                active = lead
                caches[1-active] = None
    return emitted, (prefixes, shared, active)


def indices(e, first, second=False):
    uniform = np.random.default_rng((1402900 if second else 1392900)+e).integers(0, 32, 8)
    return np.r_[64 + 32*np.arange(8) + uniform, first]


def benchmark(nets, row, rule, offset):
    methods = METHODS+('Second',) if 'late_cutoff' in rule else METHODS
    n = len(methods)
    elapsed = np.empty((n, n), np.int64)
    emissions = np.empty((n, 96), np.float32)
    decisions = np.empty((n, 3), np.int64)
    for r in range(n):
        for shift in range(n):
            j = (offset+r+shift) % n
            start = clock()
            result, code = forecast(nets, row, rule['busy'], rule['cutoff'], methods[j], rule.get('late_cutoff'))
            elapsed[r, j] = clock()-start
            if r == 0:
                emissions[j], decisions[j] = result, code
            else:
                assert np.array_equal(result, emissions[j]) and np.array_equal(code, decisions[j])
    return elapsed, emissions, decisions


def run(rows, start, timed, offset, dest, save_end):
    saved, stamp, rule = start
    learner = restore_pair(saved, stamp)
    raw = np.empty((320, 128, 2), np.float32)
    updates = np.empty(320, np.uint8)
    n = 4 if 'late_cutoff' in rule else 3
    elapsed = np.empty((9, n, n), np.int64)
    emitted = np.empty((9, n, 96), np.float32)
    decisions = np.empty((9, n, 3), np.int64)
    training = 0
    assert rows.shape == (320, 129)
    for t, row in enumerate(torch.tensor(rows, dtype=torch.long)):
        for i in np.flatnonzero(timed == t):
            for net in learner[0]:
                net.eval()
            elapsed[i], emitted[i], decisions[i] = benchmark(learner[0], row, rule, offset+i)
        before = clock()
        raw[t], updates[t] = job.step(learner, row, 'Winner', None, None)
        training += clock()-before
    assert np.isfinite(raw).all() and (elapsed > 0).all()
    np.testing.assert_array_equal(updates, raw.sum(1, dtype=float).argmin(1))
    end = job.model_state(*learner)
    final = fingerprint(end)
    assert final['steps'] == (np.array(stamp['steps'])+np.bincount(updates, minlength=2)).tolist()
    if save_end:
        torch.save(end, dest.with_suffix('.pt'))
    extra = {'late_cutoff':rule['late_cutoff']} if n == 4 else {}
    np.savez(dest, **extra, raw=raw, updates=updates, timed=timed, elapsed=elapsed, emitted=emitted,
             decisions=decisions, initial=json.dumps(stamp), final=json.dumps(final),
             busy=rule['busy'], cutoff=rule['cutoff'], train_ns=training)
    return raw, updates


def worker(core, episodes, live, out, second=False):
    os.sched_setaffinity(0, {core})
    job.te.configure()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.get_num_threads() == 1
    with np.load(out/'data.npz') as z:
        streams = {lane:z[lane] for lane in 'AB'}
    with np.load(out/'schedule.npz') as z:
        first = z['changed'].argmax(1)
    for index, e in enumerate(episodes):
        start = opening(live, e//8, second)
        timed = indices(e, first[e], second)
        if index == 0:
            nets = restore_pair(*start[:2])[0]
            for m in nets:
                m.eval()
            warm = dict(busy=0, cutoff=0.)
            if second:
                warm['late_cutoff'] = 0.
            benchmark(nets, torch.arange(129)%26 + 97, warm, 0)
            if second:
                forecast(nets, torch.arange(129)%26+97, 0, 100., 'Second', 0.)
            del nets
        results = [run(streams[lane][e], start, timed, e, out/f'{e:02}{lane}.npz', e%8 == 0)
                   for lane in 'AB']
        for x, y in zip(*results, strict=True):
            np.testing.assert_array_equal(x[:first[e]], y[:first[e]])
        print('Episode', e, 'verified shared history', first[e], 'core', core, flush=True)


def check_sources(live, out):
    hashes = read(out/'data.json')['sha256']
    for file in ('data.npz', 'schedule.npz'):
        with np.load(out/file) as z:
            for k in z.files:
                assert sha256(z[k].tobytes()).hexdigest() == hashes[k]
    manifest = live.parent/'results.sha256'
    assert sha256(manifest.read_bytes()).hexdigest() == PIN
    checked = 0
    for line in manifest.read_text().splitlines():
        h, path = line.split(maxsplit=1)
        if '/Twice/' in path and Path(path).name in ('16384.pt', 'state.json', 'trace.npz'):
            assert sha256((live/path).read_bytes()).hexdigest() == h
            checked += 1
    assert checked == 36


def main(live, out, workers, second=False, *, run_worker=worker):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Use assertions with CUDA disabled')
    check_sources(live, out)
    if any(out.glob('[0-9]*.npz')) or (out/'run.json').exists():
        raise FileExistsError('Use a fresh output directory')
    allowed = sorted(os.sched_getaffinity(0))
    assert workers > 0
    n = min(N, workers, len(allowed))
    cores = allowed[:n]
    config = dict(cores=cores, platform=platform.platform(), python=platform.python_version(),
                  cpu=next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                           if line.startswith('model name')), torch=str(torch.__version__),
                  source=subprocess.check_output(['git','rev-parse','HEAD'], cwd=job.DEV, text=True).strip())
    save(out/'run.json', config)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context('spawn')) as pool:
        jobs = [pool.submit(run_worker, core, range(i, N, n), live, out, second) for i, core in enumerate(cores)]
        for task in as_completed(jobs):
            task.result()


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
