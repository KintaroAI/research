"""F128. Start two new readers on stories alone before the F125 Fresh experiment."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import subprocess
import sys

import numpy as np
import torch

from rolling_loss import job, ARMS, read, save, fingerprint, run

PRETRAIN = 32768
SEEDS = {'02':2702, '03':2703}
TRAIN = 'a0dc78867cfdaa07303eb0139d5765ed2cc7b8e4b636a7a1cb5d2d5bb8a6cd78'
PRIOR = '548939f540389ec9fb44a844cfb3f6c2ad6b5bce9186f4ec8ecd71202ab576b7'


def separate(pre,train,tests):
    seen=set()
    for stage,batch in enumerate((pre,train,tests)):
        for row in batch:
            parts=set(job.fragments(row.tobytes()))
            if not seen.isdisjoint(parts):
                raise ValueError(f'Overlap in stage {stage}')
            seen.update(parts)


def inputs(base,prior):
    with np.load(base/'data.npz') as z:
        ordinary=z['train']
    assert job.te.digest(ordinary.tobytes())==TRAIN
    train=ordinary[:PRETRAIN]
    assert job.te.digest((prior/'data.json').read_bytes())==PRIOR
    hashes=read(prior/'data.json')['sha256']
    with np.load(prior/'data.npz') as z:
        arrays={k:z[k] for k in ('Fresh','Control','tests','fresh_labels')}
    for k,a in arrays.items():
        assert job.te.digest(a.tobytes())==hashes[k]
    for k in ('Fresh','Control'):
        separate(train,arrays[k],arrays['tests'])
    return dict(pretrain=train,**arrays)


def reader(seed):
    model=job.te.Model(200,0,seed)
    return [model],[job.slow_optimizer(model)],[0]


def warm(root,order,source):
    job.te.configure()
    torch.set_num_threads(1)
    learner=reader(SEEDS[order])
    # F125's run() expects this path. "Early" here is the initial state only.
    start=root/'initial'/order/'Early'/'Single'
    start.mkdir(parents=True)
    torch.save(learner[0][0].state_dict(),start/'untrained.pt')
    with np.load(root/'data.npz') as z:
        stream=torch.tensor(z['pretrain'],dtype=torch.long)
    raw=np.empty((PRETRAIN,128),np.float32)
    t0=monotonic()
    for i,row in enumerate(stream):
        loss,k=job.step(learner,row,'Single',None,None)
        assert k==0
        raw[i]=loss[:,0]
        if (i+1)%4096==0:
            print(order,'stories',i+1,'suffix bpc',raw[i-4095:i+1,32:].mean(dtype=float)/job.LOG,
                  'seconds',round(monotonic()-t0,1),flush=True)
        if i+1 in (1,4096,16384):
            torch.save(job.model_state(*learner),start/f'warm_{i+1:05}.pt')
    assert learner[2]==[PRETRAIN]
    np.save(start/'costs.npy',raw)
    saved=job.model_state(*learner)
    torch.save(saved,start/'00000.pt')
    save(start/'state.json',dict(seed=SEEDS[order],fingerprints={'0':fingerprint(saved)},
                                  source=source,torch=str(torch.__version__)))


def main(base,prior,root):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require CPU with assertions')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=job.DEV,text=True).strip()
    data=inputs(base,prior)
    root.mkdir(parents=True,exist_ok=False)
    np.savez(root/'data.npz',**data)
    save(root/'data.json',dict(seeds=SEEDS,sha256={k:job.te.digest(v.tobytes()) for k,v in data.items()}))
    with ProcessPoolExecutor(max_workers=10,mp_context=get_context('spawn')) as pool:
        for task in as_completed([pool.submit(warm,root,o,source) for o in SEEDS]):
            task.result()
        tasks=[pool.submit(run,root/'initial',root,o,n,a,source) for o in SEEDS
               for n in ('Fresh','Control') for a in (ARMS if n=='Fresh' else ('Monitor',))]
        for task in as_completed(tasks):
            task.result()


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
