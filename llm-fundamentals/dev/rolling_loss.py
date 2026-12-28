"""F125. Detection frequency and snapshot frequency can differ."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

import notice_style as prev
from notice_style import job, N, MIXED, ORDERS, CLOCK, read, save, fingerprint

OFFSETS = dict(Early=4052, Late=4084, Fresh=4068, Control=4068)
ARMS = ('Single','Permanent','Loss','Rolling')
SEED = 1252701
SCORES = '03d46bac9f3f98005e14b4bbc7d518bfe62eea111d46ff1d711dbcebb68559c3'
METADATA = 'ceff3f9c6c2dadfe18193962f872ac1744cf960c0c3a968d71c457d9b5ec6c16'


def schedule(name):
    n=OFFSETS[name]
    return (0,n,n+256,n+2048,n+MIXED,N)


def reorder(stream, perm):
    """Move the same 4,096 extra rows around the interleaving without duplicating any."""
    start, new = OFFSETS['Early'], OFFSETS['Fresh']
    center = stream[start:start+12288]
    other = np.concatenate((stream[:start],stream[start+12288:]))
    return prev.insert(np.concatenate((center[:MIXED][perm],center[MIXED:])),other,new)


def data(prior):
    assert job.te.digest((prior/'data.json').read_bytes()) == METADATA
    assert job.te.digest((prior/'summary.json').read_bytes()) == SCORES
    with np.load(prior/'data.npz') as z:
        assert {k:job.te.digest(z[k].tobytes()) for k in z} == read(prior/'data.json')['sha256']
        result = {k:z[k] for k in ('Early','Late','tests','shakespeare')}
        perm = np.random.default_rng(SEED).permutation(MIXED)
        result.update(Fresh=reorder(z['Early'],perm), Control=reorder(z['Plain'],perm))
        flags = z['shakespeare'].copy()
        flags[:MIXED] = flags[:MIXED][perm]
        result['fresh_labels'] = flags
        assert set(map(bytes,result['Early'])) == set(map(bytes,result['Fresh']))
        assert set(map(bytes,z['Plain'])) == set(map(bytes,result['Control']))
        assert np.array_equal(~np.all(result['Fresh']==result['Control'],axis=1),
                              prev.insert(flags,np.zeros(4096,bool),OFFSETS['Fresh']))
    return result


def check(losses):
    if len(losses)<288:
        return False
    reference = losses[-288:-32]
    return bool(losses[-32:].mean() > reference.mean()+5*reference.std(ddof=1)*np.sqrt(1/32+1/256))


def due(n, rule):
    return n>=288 and (rule=='Rolling' or n%CLOCK==0)


def scan(losses, rule):
    return next((t for t in range(288,len(losses)+1) if due(t,rule) and check(losses[:t])),None)


def run(prior,root,order,name,arm,source):
    job.te.configure()
    torch.set_num_threads(1)
    origin = prior/order/'Early'/'Single'
    start = job.load(origin/'00000.pt')
    assert fingerprint(start)==read(origin/'state.json')['fingerprints']['0']
    learner = job.restore(start,2 if arm=='Permanent' else 1)
    folder = root/order/name/(arm+'.writing')
    folder.mkdir(parents=True)
    with np.load(root/'data.npz') as z:
        train,tests=(torch.tensor(z[k],dtype=torch.long) for k in (name,'tests'))
    raw=np.full((N,128,2),-1,np.float32)
    costs=np.zeros(N,float)
    writes=np.zeros(N,np.uint8)
    stamps, snapshots, alerts = {},{},{}
    called=0 if arm=='Permanent' else None
    monitors=('Loss','Rolling') if arm=='Monitor' else (arm,) if arm in ('Loss','Rolling') else ()
    checks=0
    clock=monotonic()
    for t in range(N+1):
        if t in schedule(name):
            state=job.model_state(*learner)
            stamps[str(t)]=fingerprint(state)
            assert learner[2][0]==start[0]['step']+t-int(writes[:t].sum())
            torch.save(state,folder/f'{t:05}.pt')
            np.save(folder/f'test_{t:05}.npy',job.probe(learner[0],tests))
            assert stamps[str(t)]==fingerprint(job.model_state(*learner))
            print(order,name,arm,t,'trigger',called,'second',int(writes[:t].sum()),round(monotonic()-clock,1),flush=True)
        if t==N:
            break
        if monitors and called is None and t%CLOCK==0:
            snapshot=deepcopy(job.model_state(*learner))
            snapshots[str(t)]=fingerprint(snapshot)
        both=len(learner[0])==2
        observed,writes[t]=job.step(learner,train[t],'Winner' if both else 'Single',None,None)
        raw[t,:,:observed.shape[1]]=observed
        n=t+1
        if monitors and called is None:
            costs[t]=prev.bpc(observed[:,0])
            for rule in monitors:
                if due(n,rule):
                    checks+=1
                    if check(costs[:n]):
                        alerts.setdefault(rule,n)
            if arm in alerts:
                called=n
                torch.save(snapshot,folder/'saved.pt')
                torch.save(job.model_state(*learner),folder/'moving.pt')
                prev.promote(learner,snapshot)
                snapshot=None
    np.savez(folder/'trace.npz',online=raw,updates=writes)
    save(folder/'state.json',dict(order=order,name=name,arm=arm,trigger=called,alerts=alerts,checks=checks,
                                  copies=snapshots,fingerprints=stamps,source=source,torch=str(torch.__version__)))
    folder.rename(root/order/name/arm)


def main(prior,root):
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Require assertions and CPU only')
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=job.DEV,text=True).strip()
    arrays=data(prior)
    root.mkdir(parents=True,exist_ok=False)
    np.savez(root/'data.npz',**arrays)
    save(root/'data.json',dict(seed=SEED,sha256={k:job.te.digest(v.tobytes()) for k,v in arrays.items()}))
    jobs=[(o,k,a) for o in ORDERS for k in OFFSETS
          for a in (ARMS if k=='Fresh' else ('Monitor',) if k=='Control' else ('Rolling',))]
    with ProcessPoolExecutor(max_workers=14,mp_context=get_context('spawn')) as pool:
        tasks=[pool.submit(run,prior,root,*spec,source) for spec in jobs]
        for task in as_completed(tasks):
            task.result()


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
