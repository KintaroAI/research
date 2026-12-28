"""F134. Combine F131's causal detector with F129's partial backup and activation."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from compact_split import (ARMS, N, CLOCK, job, keep, activate, independent, fingerprint,
                           schedule, stamp, read, save)
from twice_learn import SEEDS, Twice

MATERIAL = 'dd5d9da5c182d51a77423d09be82c789be71cee96b602cba32a97be906502bfb'
# F132 kept the on-disk key Fresh for the Gradual trajectory.
KEY = 'Fresh'


def observe(detector, loss):
    """Use only the just-completed, pre-update forecasts of this reader."""
    assert loss.shape == (128, 1)
    halves = [loss[:32, 0].mean(dtype=float), loss[32:, 0].mean(dtype=float)]
    return detector.observe(np.array(halves)/np.log(2))


def run(prior, out, seed, arm, source):
    job.te.configure()
    torch.set_num_threads(1)
    assert torch.get_num_threads() == 1
    initial = job.load(prior/seed/KEY/'Single'/'00000.pt')
    learner = job.restore(initial, 1)
    del initial
    assert learner[2] == [32768]
    private = [k for k, p in learner[0][0].named_parameters() if independent(arm, k, p)]
    folder = out/seed/(arm+'.writing')
    folder.mkdir(parents=True)
    with np.load(prior/'data.npz') as z:
        train, tests = (torch.tensor(z[k], dtype=torch.long) for k in (KEY, 'tests'))
    raw = np.full((N, 128, 2), -1, np.float32)
    writes = np.zeros(N, np.uint8)
    marks, copies = {}, 0
    backup = trigger = counts = checks = None
    detector = Twice()
    start = monotonic()

    def current():
        return stamp(learner, private) if trigger else fingerprint(job.model_state(*learner))

    for i in range(N+1):
        if i in schedule(KEY):
            marks[str(i)] = current()
            torch.save(job.model_state(*learner), folder/f'{i:05}.pt')
            np.save(folder/f'test_{i:05}.npy', job.probe(learner[0], tests))
            assert marks[str(i)] == current()
            print(seed, arm, i, 'trigger', trigger, 'second', int(writes[:i].sum()),
                  round(monotonic()-start, 1), flush=True)
        if i == N:
            break
        if trigger is None and i % CLOCK == 0:
            backup = None
            backup = keep(learner, private)
            copies += 1
        loss, writes[i] = job.step(learner, train[i], 'Winner' if trigger else 'Single', None, None)
        raw[i, :, :loss.shape[1]] = loss
        if trigger is None and observe(detector, loss):
            trigger, checks = i+1, detector.checks
            detector = None
            torch.save(backup, folder/'partial.pt')
            counts = activate(learner, arm, backup)
            backup = None
            marks['split'] = current()
            torch.save(job.model_state(*learner), folder/'split.pt')
    assert trigger is not None, 'F132 activation did not reproduce'
    np.savez(folder/'trace.npz', online=raw, updates=writes)
    save(folder/'state.json', dict(seed=seed, arm=arm, trigger=trigger, copies=copies, checks=checks,
                                   keys=private, counts=counts, fingerprints=marks,
                                   source=source, torch=str(torch.__version__)))
    folder.rename(out/seed/arm)


def main(prior, out):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require assertions and CPU')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=job.DEV, text=True).strip()
    assert job.te.digest((prior/'data.json').read_bytes()) == MATERIAL
    with np.load(prior/'data.npz') as z:
        assert {k:job.te.digest(z[k].tobytes()) for k in z} == read(prior/'data.json')['sha256']
    for seed in SEEDS:
        base = prior/seed/KEY/'Single'
        assert fingerprint(job.load(base/'00000.pt')) == read(base/'state.json')['fingerprints']['0']
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context('spawn')) as pool:
        jobs = [pool.submit(run, prior, out, s, a, source) for s in SEEDS for a in ARMS]
        for task in as_completed(jobs):
            task.result()


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
