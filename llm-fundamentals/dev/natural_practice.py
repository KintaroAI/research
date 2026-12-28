"""F122. Interleave ordinary Shakespeare and stories at F121's positions."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

import absence_text
from learning_text import plays
import teach_residual as job
from teach_residual import CHECKS, ORDERS, STEPS, read, save, fingerprint
from tree_text import mt, windows

ARMS = (*job.ARMS, 'Source')
SEED = 1222701
TEST = 506


def select(sequence, seen, count):
    """Screen all new Shakespeare passages against the same 48-byte exclusions."""
    accepted, dropped, positions = [], [], []
    for offset, row in sequence:
        if not absence_text.accept(row, seen):
            dropped.append(offset)
            continue
        accepted.append(row)
        positions.append(offset)
        if len(accepted) == count:
            return np.frombuffer(b''.join(accepted), np.uint8).reshape(count, 129), positions, dropped
    raise ValueError('Too little unseen Shakespeare')


def data(tree, fixed, prior, base, previous, paired):
    common, info = job.data(base, previous)
    assert read(paired/'data.json') == info
    with np.load(paired/'data.npz') as src:
        assert set(src.files) == set(common)
        for key, value in common.items():
            np.testing.assert_array_equal(src[key], value, strict=True)
    flags = common['reverse']
    seen, older = absence_text.history(tree, fixed, prior)
    seen.update(windows(mt.normalize(mt.read('S').decode()), 48))
    with np.load(base/'data.npz') as src:
        np.testing.assert_array_equal(src['test'][:-512], older, strict=True)
        for group in ('train', 'test'):
            seen.update(windows(src[group].tobytes(), 48))
        train = src['train'][info['indices']]
        held = src['test'][-512:][job.shift_text.held_indices()]
    undo = np.arange(256, dtype=np.uint8)
    undo[114], undo[115] = 115, 114
    np.testing.assert_array_equal(train[~flags], undo[common['train'][~flags]], strict=True)
    np.testing.assert_array_equal(held, undo[common['tests'][:TEST]], strict=True)
    sequence = plays(tree, read(tree/'data.json'), np.random.default_rng(SEED))
    rows, starts, omitted = select(sequence, seen, int(flags.sum())+TEST)
    train[flags] = rows[:-TEST]
    arrays = dict(train=train, tests=np.vstack((held, rows[-TEST:])), shakespeare=flags)
    return arrays, dict(seed=SEED, indices=info['indices'], starts=starts, omitted=omitted,
                        sha256={k: mt.digest(v.tobytes()) for k, v in arrays.items()})


def diagnostic(arm, root, order):
    """Only the diagnostic arm may read source identity. Lag reads past Hard choices."""
    if arm == 'Source':
        with np.load(root/'data.npz') as z:
            return z['shakespeare'].astype(np.uint8)
    if arm == 'Lag':
        return np.r_[np.uint8(0), np.load(root/order/'Hard'/'choices.npy')[:-1]]
    return None


def run(root, single, previous, order, arm, source):
    job.te.configure()
    torch.set_num_threads(1)
    history = np.load(previous/(order+'-0')/'before.npy')
    assert history.shape == (256,) and np.isfinite(history).all()
    threshold = float(history.mean()+3*history.std(ddof=1))
    start = single/order/'32768'
    initial = job.load(start/'Most.pt')
    assert fingerprint(initial) == read(start/'state.json')['arms']['Most']['fingerprints']
    copies = 1 if arm == 'Single' else 2
    learner = job.restore(initial, copies)
    folder = root/order/(arm+'.writing')
    folder.mkdir(parents=True)
    with np.load(root/'data.npz') as z:
        train, tests = (torch.tensor(z[k], dtype=torch.long) for k in ('train', 'tests'))
    forced = diagnostic(arm, root, order)
    raw = np.empty((STEPS,128,copies), np.float32)
    choices = np.empty(STEPS, np.uint8)
    stamps = {}
    clock = monotonic()
    for i in range(STEPS+1):
        if i in CHECKS:
            state = job.model_state(*learner)
            stamps[str(i)] = fingerprint(state)
            assert learner[2] == [initial[0]['step']+int((choices[:i] == k).sum()) for k in range(copies)]
            torch.save(state, folder/f'{i:05}.pt')
            np.save(folder/f'test_{i:05}.npy', job.probe(learner[0], tests))
            assert stamps[str(i)] == fingerprint(job.model_state(*learner))
            print(order, arm, i, int(choices[:i].sum()), round(monotonic()-clock, 1), flush=True)
        if i < STEPS:
            # Lag's existing post-forecast branch takes a fixed update index.
            rule, index = (arm, None) if forced is None else ('Lag', int(forced[i]))
            raw[i], choices[i] = job.step(learner, train[i], rule, threshold, index)
    np.save(folder/'online.npy', raw)
    np.save(folder/'choices.npy', choices)
    save(folder/'state.json', dict(order=order, arm=arm, threshold=threshold, fingerprints=stamps,
                                   source=source, torch=str(torch.__version__)))
    folder.rename(root/order/arm)
    return order, arm


def main(tree, fixed, prior, base, single, previous, paired, root):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require assertions and CPU only')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=job.DEV, text=True).strip()
    arrays, info = data(tree, fixed, prior, base, previous, paired)
    root.mkdir(parents=True, exist_ok=False)
    np.savez(root/'data.npz', **arrays)
    save(root/'data.json', info)
    print('Omitted', len(info['omitted']), 'Shakespeare rows', flush=True)
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context('spawn')) as pool:
        def send(order, arm):
            return pool.submit(run, root, single, previous, order, arm, source)
        initial = [send(o, a) for o in ORDERS for a in ARMS if a != 'Lag']
        controls = []
        for task in as_completed(initial):
            order, arm = task.result()
            if arm == 'Hard':
                controls.append(send(order, 'Lag'))
        for task in controls:
            task.result()


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
