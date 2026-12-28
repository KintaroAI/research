"""F135. Apply F125 and F131 unchanged to all twelve F133 gradual streams."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from rolling_loss import job, read
import rolling_loss
import twice_learn

PAIRED = 'f77ac015bb685f93c4758b6fd0c7b0b00d84fb92ea4941b426b4790ff94273a3'
ARMS = ('Single','Permanent','Twice')
TESTS = '9c4c70cfe9702aa8fe3ac9522ca193ddbf8f4a72d788fb87ac4d4d2b61c533c4'
STARTS = ('ec8e757f52773bf7294e8558482191d51c7d9d1fe5547d977cbe2eac47c690ce',
          'f51d454edd8138374bc24c5b1ed09198f1d291118a75b0ae2315f1a81e9577b0')


def identity(t):
    return f'{t:02}', ('02','03')[t%2]


def run(prior,root,trial,arm,source):
    name,seed = identity(trial)
    out = root/name
    if arm=='Twice':
        # F131 expects a Rolling directory with the opening state. Expose only
        # the unmodified F128 opening and the common train/test arrays.
        with TemporaryDirectory() as d:
            stage = Path(d)
            (stage/'data.npz').symlink_to((out/'data.npz').resolve())
            link = stage/seed/'Fresh'/'Rolling'
            link.parent.mkdir(parents=True)
            link.symlink_to((prior/'initial'/seed/'Early'/'Single').resolve(),target_is_directory=True)
            twice_learn.run(stage,out,seed,'Fresh',source)
    else:
        assert arm in ARMS
        rolling_loss.run(prior/'initial',out,seed,'Fresh',arm,source)


def main(prior,pairs,root,jobs):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require CPU and assertions')
    source = subprocess.check_output(['git','rev-parse','HEAD'],cwd=job.DEV,text=True).strip()
    assert job.te.digest((prior/'data.json').read_bytes())==twice_learn.F128
    assert job.te.digest((pairs/'data.json').read_bytes())==PAIRED
    with np.load(prior/'data.npz') as z:
        tests = z['tests']
    assert job.te.digest(tests.tobytes())==TESTS
    pins = read(pairs/'data.json')['hashes']
    root.mkdir(parents=True,exist_ok=False)
    for t in range(12):
        name,seed = identity(t)
        opening = prior/'initial'/seed/'Early'/'Single'/'state.json'
        assert read(opening)['fingerprints']['0']['models']==[STARTS[t%2]]
        key = name+'-Gradual'
        rows = np.load(pairs/(key+'.npy'))
        assert job.te.digest(rows.tobytes())==pins[key]
        (root/name).mkdir()
        np.savez(root/name/'data.npz',Fresh=rows,tests=tests)
    with ProcessPoolExecutor(max_workers=jobs,mp_context=get_context('spawn')) as pool:
        for task in as_completed([pool.submit(run,prior,root,t,a,source)
                                  for t in range(12) for a in ARMS]):
            task.result()


if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
