"""F126. Learn from each pair's own decisions with a private subset of weights."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from private_style import (job, W, STEPS, CHECKS, ORDERS, NATURAL, read, save, private,
                           inventory, stamp)

ARMS = ('Feedforward','Norms','Interface','Early','Late','Two')


def independent(arm,key,p):
    assert arm in ARMS
    if arm=='Two':
        return key.startswith(('first.','mid.'))
    if private('Feedforward',key,p):
        return True
    if arm=='Norms':
        return p.ndim==1
    if arm=='Interface':
        return private('Interface',key,p)
    if arm in ('Early','Late'):
        layer='first.' if arm=='Early' else 'last.'
        return key.startswith(layer) and private('Attention',key,p)
    return False


def restrict(learner,arm):
    nets,opts,_=learner
    keys=[k for k,p in nets[0].named_parameters() if independent(arm,k,p)]
    for j,(net,opt) in enumerate(zip(nets,opts,strict=True)):
        for k,p in net.named_parameters():
            if k not in keys:
                del opt.state[p]
                p.requires_grad_(False)
                if j:
                    ref=nets[0].get_parameter(k)
                    assert torch.equal(p,ref)
                    with torch.no_grad():
                        p.set_(ref)
        opt.param_groups[0]['params']=[net.get_parameter(k) for k in keys]
    return keys


def run(mix,root,order,arm,source):
    job.te.configure()
    torch.set_num_threads(1)
    base=mix/order/'Winner'
    pair=job.load(base/'00000.pt')
    assert job.fingerprint(pair)==read(base/'state.json')['fingerprints']['0']
    initial=pair[:1]
    assert job.fingerprint(pair)==job.fingerprint(initial*2)
    learner = job.restore(initial,2)
    keys = restrict(learner, arm)
    counts = inventory(learner,keys)
    folder = root/order/(arm+'.writing')
    folder.mkdir(parents=True)
    with np.load(mix/'data.npz') as z:
        train, tests = (torch.tensor(z[k], dtype=torch.long) for k in ('train', 'tests'))
    raw = np.empty((STEPS,128,2), np.float32)
    choices = np.zeros(STEPS, np.uint8)
    marks = {}
    clock = monotonic()
    for i in range(STEPS+1):
        if i in CHECKS:
            marks[str(i)] = stamp(learner,keys)
            assert marks[str(i)]['fixed'] == marks['0']['fixed']
            assert learner[2] == [initial[0]['step']+int((choices[:i]==j).sum()) for j in (0,1)]
            torch.save(job.model_state(*learner), folder/f'{i:05}.pt')
            probe = job.probe(learner[0],tests)
            if i == 0:
                np.testing.assert_array_equal(probe, np.load(mix/order/'Winner'/'test_00000.npy'), strict=True)
            np.save(folder/f'test_{i:05}.npy',probe)
            assert marks[str(i)] == stamp(learner,keys)
            print(order,arm,i,counts['private'],round(monotonic()-clock,1),flush=True)
        if i<STEPS:
            raw[i],choices[i]=job.step(learner,train[i],'Winner',None,None)
    np.testing.assert_array_equal(choices,raw.sum(axis=1,dtype=float).argmin(axis=1))
    np.save(folder/'online.npy', raw)
    np.save(folder/'choices.npy', choices)
    save(folder/'state.json', dict(order=order, arm=arm, keys=keys, counts=counts,
                                    fingerprints=marks, source=source, torch=str(torch.__version__)))
    folder.rename(root/order/arm)


def main(mix, root):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require assertions and CPU only')
    source = subprocess.check_output(['git','rev-parse','HEAD'], cwd=job.DEV,text=True).strip()
    with np.load(mix/'data.npz') as z:
        assert {k:job.te.digest(z[k].tobytes()) for k in z} == NATURAL
    root.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=12, mp_context=get_context('spawn')) as pool:
        fits = [pool.submit(run,mix,root,o,k,source) for o in ORDERS for k in ARMS]
        for task in as_completed(fits):
            task.result()


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
