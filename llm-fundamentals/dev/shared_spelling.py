"""F117. Translate the read through a changing model, keep its updates unchanged."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from wake_parent import source, read
from protect_return import (N,HISTORY,OFFSETS,DURATION,DEV,inputs,exchanged,restore,te,eb,lr,fr)
import lock_map as maps


def translate(lock):
    """Permutation of the 27 active symbols. Other byte identities stay unchanged."""
    table = np.arange(256,dtype=np.uint8)
    if lock['accepted']:
        perm = np.array(lock['permutation'])
        alphabet = np.asarray(list(maps.SYMBOLS),dtype=np.uint8)
        np.testing.assert_array_equal(np.sort(perm),np.arange(len(alphabet)))
        table[alphabet] = alphabet[perm]
    return table


def discover(out, snapshot, raw, rows):
    assert rows.shape==(maps.LOCK,129) and raw.shape==(maps.LOCK,128)
    # The frozen snapshot is already in use. F99 makes a temporary working
    # copy for the tied-embedding calculation. Only the map is differentiated.
    trial = maps.Trial(maps.bs.Branch(snapshot[0][0],'map'),.01)
    trace = trial.advance(rows,0).numpy()
    prior = raw.ravel().astype(np.float64)/maps.LOG2
    lock = maps.choose_lock(trial.states,prior,trace)
    checkpoint = {str(n):trial.states[str(n)]['mapping'].numpy() for n in maps.READS}
    np.savez(out/'map.npz',continuous=trace,**checkpoint)
    return lock


@torch.no_grad()
def read_through(learner,row):
    return fr.predict(learner[0][0].eval(),row[None])[0].cpu().numpy()


def run(p,folder,order,name,history,rows,probes):
    state,t,snap,baseline = history
    cut = t+maps.LOCK
    mid = OFFSETS[name]+DURATION
    assert t<cut<mid<N
    def recover(n):
        return restore(p/f'{n:05}.pt',state['fingerprints'][str(n)])
    folder.mkdir(parents=True)
    fixed = recover(snap)
    fixed_hash = eb.fingerprints(fixed)
    raw = torch.as_tensor(rows[HISTORY:],device='cuda',dtype=torch.long)
    with np.load(p/'train.npz') as z:
        prior = z[f'saved_{snap}'][t:cut]
    lock = discover(folder,fixed,prior,raw[t:cut])
    assert eb.fingerprints(fixed)==fixed_hash
    lookup = translate(lock)
    print(order,name,'map at',cut,lock,flush=True)
    # Translate only the material available for the new reading. The early
    # pre-update losses and forecasts before the lock are taken from F113.
    alternate = torch.as_tensor(lookup[rows[HISTORY+cut:]],device='cuda',dtype=torch.long)
    held = torch.as_tensor(lookup[probes],device='cuda',dtype=torch.long)
    frozen = lr.inspect(fixed[0],alternate)[:,:,0]
    check_saved = lr.inspect(fixed[0],held)[:,:,0]
    assert eb.fingerprints(fixed)==fixed_hash
    del fixed
    model = recover(t)
    stamps = {str(t):eb.fingerprints(model)}
    marks = {int(k) for k in state['fingerprints'] if int(k)>cut} | {cut}
    assert {mid,N} <= marks
    moving = np.empty((N-t,128),np.float32)
    view = np.empty((N-cut,128,2),np.float32)
    view[:,:,1] = frozen
    start = time.monotonic()
    for i in range(t,N):
        if i>=cut:
            view[i-cut,:,0] = read_through(model,alternate[i-cut])
        moving[i-t] = lr.update(model,0,raw[i])
        n = i+1
        if n in marks:
            stamp = stamps[str(n)] = eb.fingerprints(model)
            np.testing.assert_array_equal(moving[:n-t],baseline[t:n])
            if n==cut:
                torch.save(eb.fork.model_state(*model),folder/f'{cut:05}.pt')
            else:
                assert stamp==state['fingerprints'][str(n)]
            if n in (mid,N):
                counter = np.stack((lr.inspect(model[0],held)[:,:,0],check_saved),axis=2)
                assert eb.fingerprints(model)==stamp
                with np.load(p/'test.npz') as z:
                    # Check tied byte relabeling against actual known paired
                    # inputs. No hidden test answer informs map choice.
                    for a,b in ((slice(-512,None),slice(-1024,-512)),
                                (slice(-1024,-512),slice(-512,None))):
                        if np.array_equal(lookup[probes[a]],probes[b]):
                            np.testing.assert_array_equal(counter[a,:,0],z[f'moving_{n}'][b])
                            np.testing.assert_array_equal(counter[a,:,1],z[f'saved_{snap}'][b])
                np.save(folder/f'test_{n:05}.npy',counter)
            print(order,name,n,'elapsed',round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(view).all()
    np.save(folder/'xview.npy',view)
    np.save(folder/'moving.npy',moving)
    code = {Path(m.__file__).name:te.digest(Path(m.__file__).read_bytes())
            for m in list(sys.modules.values()) if getattr(m,'__file__',None)
            and Path(m.__file__).resolve().parent==DEV}
    meta = dict(order=order,case=name,alarm=t,snapshot=snap,fingerprints=stamps,
                lock=lock,data=state['data'],gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),cuda=torch.version.cuda,seed=eb.SEED,
                code=code,source=subprocess.check_output(
                    ['git','rev-parse','HEAD'],cwd=DEV,text=True).strip())
    (folder/'state.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    folder.rename(folder.parent/name)


def main(base,up,out,order):
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert order in ('SG','GS')
    te.configure()
    x, tests, swap = inputs(base)
    for name in OFFSETS:
        rows = exchanged(x,swap,name)
        history = source(up,order,name,rows,tests)
        if history is None:
            continue
        if not (out/order/name/'state.json').exists():
            run(up/order/name,out/order/(name+'.writing'),order,name,history,rows,tests)


if __name__=='__main__':
    main(*(Path(p) for p in sys.argv[1:4]),sys.argv[4])
