"""F132. Reuse F125 and F131 training loops with the F127 order and F128 initializations."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from first_play import separate
import rolling_loss as rolling
import twice_learn as twice

SEEDS = twice.SEEDS
ARMS = ('Single', 'Permanent', 'Rolling', 'Twice')
STARTS = {'02': '5f8df8b1b4b5467c6f10e933b8ebf05e5dca31c9187b75c22d2ae210536d1989',
          '03': 'c54b645650f119bf636d47b040a77663ec847e42ba461bb27c2937199c83ca65'}


def material(gradual, new):
    """Fresh is the checkpoint schedule and on-disk key. Both texts are F127's."""
    digest = rolling.job.te.digest
    for path, pin in ((gradual, twice.PINS[2]), (new, twice.F128)):
        assert digest((path/'data.json').read_bytes()) == pin
        with np.load(path/'data.npz') as z:
            assert {k: digest(z[k].tobytes()) for k in z} == rolling.read(path/'data.json')['sha256']
    with np.load(gradual/'data.npz') as g, np.load(new/'data.npz') as n:
        rows = dict(Fresh=g['Gradual'], Control=g['Control'], tests=g['tests'], fresh_labels=g['labels'])
        np.testing.assert_array_equal(n['tests'], g['tests'])
        for k in ('Fresh', 'Control'):
            separate(n['pretrain'], rows[k], rows['tests'])
    for seed in SEEDS:
        origin = new/'initial'/seed/'Early'/'Single'
        assert digest((origin/'state.json').read_bytes()) == STARTS[seed]
        assert rolling.fingerprint(rolling.job.load(origin/'00000.pt')) == (
            rolling.read(origin/'state.json')['fingerprints']['0'])
    return rows


def link_openings(stage, new, out):
    """Give Twice only the same opening files used by F125. No F128 live traces."""
    (stage/'data.npz').symlink_to((out/'data.npz').resolve())
    for seed in SEEDS:
        folder = stage/seed/'Fresh'
        folder.mkdir(parents=True)
        (folder/'Rolling').symlink_to((new/'initial'/seed/'Early'/'Single').resolve(), target_is_directory=True)


def main(gradual, new, out):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Use assertions and CPU')
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=rolling.job.DEV, text=True).strip()
    rows = material(gradual, new)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out/'data.npz', **rows)
    rolling.save(out/'data.json', dict(schedule='Gradual', starts=STARTS,
                 sha256={k: rolling.job.te.digest(a.tobytes()) for k, a in rows.items()}))
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        link_openings(stage, new, out)
        with ProcessPoolExecutor(max_workers=10, mp_context=get_context('spawn')) as pool:
            tasks = [pool.submit(twice.run, stage, out, s, 'Fresh', source) for s in SEEDS]
            tasks.extend(pool.submit(rolling.run, new/'initial', out, s, name, arm, source)
                         for s in SEEDS for name, arms in [('Fresh', ARMS[:-1]), ('Control', ('Monitor',))]
                         for arm in arms)
            for task in as_completed(tasks):
                task.result()


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
