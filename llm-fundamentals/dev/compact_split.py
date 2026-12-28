"""F129. A moving reader can make a smaller backup than a complete learner."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from rolling_loss import (job, prev, ORDERS, N, CLOCK, read, save, fingerprint, check, schedule)
from choose_style import W, independent, restrict, inventory, stamp

ARMS=('Interface','Late')
STREAMS=('Early','Late','Fresh')
META='548939f540389ec9fb44a844cfb3f6c2ad6b5bce9186f4ec8ecd71202ab576b7'
REFERENCE='36e03e44c39f30728e70a33be7946b9be3fd114faa8042c20959e1c85029f492'


def keep(learner,keys):
    nets,opts,steps=learner
    assert len(nets)==1
    weights,moments={},{}
    for key in keys:
        p=nets[0].get_parameter(key)
        weights[key]=p.detach().clone()
        moments[key]=deepcopy(opts[0].state[p])
    return dict(weights=weights,moments=moments,step=steps[0])


def activate(learner,arm,saved):
    """Use current shared weights for both paths. Newly allocated tensors are temporary."""
    nets,opts,steps=learner
    assert len(nets)==1
    net=deepcopy(nets[0])
    opt=job.slow_optimizer(net)
    opt.param_groups[0]['lr']=1e-4
    for k,p in net.named_parameters():
        if k in saved['weights']:
            with torch.no_grad():
                p.copy_(saved['weights'][k])
            opt.state[p]=saved['moments'][k]
        else:
            # restrict() removes shared slots in both optimizers before the next call.
            opt.state[p]={}
    nets.append(net)
    opts.append(opt)
    steps.append(saved['step'])
    keys=restrict(learner,arm)
    assert keys==list(saved['weights'])==list(saved['moments'])
    return inventory(learner,keys)


def run(prior,root,order,name,arm,source):
    job.te.configure()
    torch.set_num_threads(1)
    initial=job.load(prior/order/name/'Rolling'/'00000.pt')
    learner=job.restore(initial,1)
    del initial
    keys=[k for k,p in learner[0][0].named_parameters() if independent(arm,k,p)]
    folder=root/order/name/(arm+'.writing')
    folder.mkdir(parents=True)
    with np.load(prior/'data.npz') as z:
        train,tests=(torch.tensor(z[k],dtype=torch.long) for k in (name,'tests'))
    raw=np.full((N,128,2),-1,np.float32)
    costs=np.empty(N,float)
    writes=np.zeros(N,np.uint8)
    marks,backup,trigger,counts={},None,None,None
    copies=0
    t0=monotonic()
    for t in range(N+1):
        if t in schedule(name):
            def state():
                return stamp(learner,keys) if trigger else fingerprint(job.model_state(*learner))
            marks[str(t)]=state()
            torch.save(job.model_state(*learner),folder/f'{t:05}.pt')
            np.save(folder/f'test_{t:05}.npy',job.probe(learner[0],tests))
            assert marks[str(t)]==state()
            print(order,name,arm,t,'trigger',trigger,'second',int(writes[:t].sum()),
                  round(monotonic()-t0,1),flush=True)
        if t==N:
            break
        if trigger is None and t%CLOCK==0:
            backup=None
            backup=keep(learner,keys)
            copies+=1
        observed,writes[t]=job.step(learner,train[t],'Winner' if trigger else 'Single',None,None)
        raw[t,:,:observed.shape[1]]=observed
        if trigger is None:
            costs[t]=prev.bpc(observed[:,0])
            if check(costs[:t+1]):
                trigger=t+1
                torch.save(backup,folder/'partial.pt')
                counts=activate(learner,arm,backup)
                backup=None
                marks['split']=stamp(learner,keys)
                torch.save(job.model_state(*learner),folder/'split.pt')
    assert trigger is not None, 'Original Rolling alert must reproduce'
    np.savez(folder/'trace.npz',online=raw,updates=writes)
    save(folder/'state.json',dict(order=order,name=name,arm=arm,trigger=trigger,copies=copies,
                                  keys=keys,counts=counts,fingerprints=marks,source=source,
                                  torch=str(torch.__version__)))
    folder.rename(root/order/name/arm)


def main(prior,root):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('CPU with assertions required')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=job.DEV,text=True).strip()
    assert job.te.digest((prior/'data.json').read_bytes())==META
    with np.load(prior/'data.npz') as z:
        assert {k:job.te.digest(z[k].tobytes()) for k in z}==read(prior/'data.json')['sha256']
    root.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=12,mp_context=get_context('spawn')) as pool:
        jobs=[pool.submit(run,prior,root,o,k,a,source) for o in ORDERS for k in STREAMS for a in ARMS]
        for task in as_completed(jobs):
            task.result()


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
