"""F131. Activate a temporary copy when both parts are hard twice in 128."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from rolling_loss import job, prev, ORDERS, N, CLOCK, read, save, fingerprint, schedule
from rare_passages import PINS

F128='33b5d0b962f261643d4fdfa033bd45ac9223f12149cdef2543217c555ff6db58'
SEEDS=('02','03')
TRIALS=tuple((o,k) for o in ORDERS for k in ('Early','Late','Fresh','Gradual'))+tuple((o,'Fresh') for o in SEEDS)


class Twice:
    """Keep two circular histories of losses and the last exceedance time."""
    def __init__(self):
        self.losses=np.empty((256,2),float)
        self.n=self.checks=0
        self.last=None

    def observe(self,bpc):
        trigger=False
        if self.n>=256:
            self.checks+=1
            limit=self.losses.mean(axis=0)+3*self.losses.std(axis=0,ddof=1)
            if (bpc>limit).all():
                trigger=self.last is not None and self.n-self.last<128
                self.last=self.n
        self.losses[self.n%256]=bpc
        self.n+=1
        return trigger


def run(prior,root,order,stream,source):
    job.te.configure()
    torch.set_num_threads(1)
    # F127 Gradual has the same checkpoint schedule as F125 Fresh.
    name='Fresh' if stream=='Gradual' else stream
    arm='Twice'
    origin=prior/order/stream/'Rolling'
    start=job.load(origin/'00000.pt')
    assert fingerprint(start)==read(origin/'state.json')['fingerprints']['0']
    learner=job.restore(start,1)
    del start
    folder=root/order/stream/'Twice.writing'
    folder.mkdir(parents=True)
    with np.load(prior/'data.npz') as z:
        train,tests=(torch.tensor(z[k],dtype=torch.long) for k in (stream,'tests'))
    raw=np.full((N,128,2),-1,np.float32)
    writes=np.zeros(N,np.uint8)
    stamps,snapshots,alerts={},{},{}
    called=None
    rule=Twice()
    clock=monotonic()
    for t in range(N+1):
        if t in schedule(name):
            stamps[str(t)]=fingerprint(job.model_state(*learner))
            torch.save(job.model_state(*learner),folder/f'{t:05}.pt')
            np.save(folder/f'test_{t:05}.npy',job.probe(learner[0],tests))
            assert stamps[str(t)]==fingerprint(job.model_state(*learner))
            print(order,stream,arm,t,'trigger',called,'second',int(writes[:t].sum()),round(monotonic()-clock,1),flush=True)
        if t==N:
            break
        if called is None and t%CLOCK==0:
            snapshot=deepcopy(job.model_state(*learner))
            snapshots[str(t)]=fingerprint(snapshot)
        observed,writes[t]=job.step(learner,train[t],'Winner' if called else 'Single',None,None)
        raw[t,:,:observed.shape[1]]=observed
        if called is None:
            parts=np.array([v.mean(dtype=float) for v in (observed[:32,0],observed[32:,0])])/np.log(2)
            if rule.observe(parts):
                called=t+1
                alerts[arm]=called
                torch.save(snapshot,folder/'saved.pt')
                torch.save(job.model_state(*learner),folder/'moving.pt')
                prev.promote(learner,snapshot)
                snapshot=None
    np.savez(folder/'trace.npz',online=raw,updates=writes)
    save(folder/'state.json',dict(order=order,name=name,arm=arm,trigger=called,alerts=alerts,checks=rule.checks,
                                  copies=snapshots,fingerprints=stamps,source=source,torch=str(torch.__version__)))
    folder.rename(root/order/stream/arm)


def main(abrupt,gradual,new,root):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require CPU and assertions')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=job.DEV,text=True).strip()
    for base,pin in zip((abrupt,gradual,new),(*PINS[1:],F128),strict=True):
        assert job.te.digest((base/'data.json').read_bytes())==pin
        with np.load(base/'data.npz') as z:
            assert {k:job.te.digest(z[k].tobytes()) for k in z}==read(base/'data.json')['sha256']
    root.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=10,mp_context=get_context('spawn')) as pool:
        jobs=[pool.submit(run,new if o in SEEDS else gradual if k=='Gradual' else abrupt,root,o,k,source)
              for o,k in TRIALS]
        for task in as_completed(jobs):
            task.result()


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
