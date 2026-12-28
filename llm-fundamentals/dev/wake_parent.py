"""F115. Learn from the completed outcome with at most one update per passage."""
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import torch

from protect_return import (N, HISTORY, OFFSETS, DURATION, DEV, exchanged, inputs, alarm_time,
                            lr, eb, te, load, CLOCK, fr)

ARMS = ('Winner','Skip')


def action(losses, arm):
    """Return the copy to train after the unaltered forecasts have been scored."""
    assert losses.shape==(128,2) and arm in ARMS and np.isfinite(losses).all()
    a,b = losses.sum(axis=0,dtype=np.float64)
    return 0 if a<=b else (1 if arm=='Winner' else None)


def step(models, row, arm):
    nets, opts, clocks = models
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    current = fr.predict(nets[0].train(),row[None])[0]
    with torch.set_grad_enabled(arm=='Winner'):
        saved = fr.predict(nets[1].train(),row[None])[0]
    raw = torch.stack((current.detach(),saved.detach()),dim=-1).cpu().numpy()
    which = action(raw, arm)
    if which is not None:
        for group in opts[which].param_groups:
            group['lr'] = .001  # the inherited pre-hook multiplies this by 0.1
        (current,saved)[which].mean().backward()
        torch.nn.utils.clip_grad_norm_(nets[which].parameters(),1.,error_if_nonfinite=True)
        opts[which].step()
        clocks[which] += 1
        eb.cold.rate(opts[which],clocks[which])
    return raw,which


def read(p):
    return json.loads(p.read_text())


def source(up,order,name,rows,held):
    p = up/order/name
    state = read(p/'state.json')
    assert (state['order'],state['case'],state['seed'])==(order,name,eb.SEED)
    assert state['data']==dict(stream=te.digest(rows.tobytes()),tests=te.digest(held.tobytes()))
    assert (state['gpu'],state['torch'],state['cuda'])==(
        torch.cuda.get_device_name(),str(torch.__version__),torch.version.cuda)
    for k,h in state['code'].items():
        assert te.digest((DEV/k).read_bytes())==h,k
    with np.load(p/'train.npz') as z:
        mask = z['mask']
        prefix = z['originals'][:,:32].sum(axis=1,dtype=np.float64)
        assert mask.shape==prefix.shape==(N+HISTORY,4)
        trigger = alarm_time(np.where(mask,prefix,np.inf).argmin(axis=1))
        baseline = z['moving']
    assert trigger==state['alarm']==state['active']['Recent']
    snap = state['kept']['Recent']
    if name=='Plain':
        assert trigger is None and snap is None
        return None
    off = OFFSETS[name]
    if trigger is None or not off<trigger<=off+DURATION:
        raise RuntimeError('F113 detection failed for '+order+' '+name)
    assert snap==trigger//CLOCK*CLOCK
    return state,trigger,snap,baseline


def learn(up,out,order,name,arm,history,train,held):
    p = up/order/name
    root = out/order/name
    folder = root/(arm+'.writing')
    folder.mkdir(parents=True)
    state,t,snap,baseline = history
    start = load(p/f'{t:05}.pt') + load(p/f'{snap:05}.pt')
    pair = eb.returns.restore(start,eb.SEED)
    initial = eb.fingerprints(pair)
    for k,v in initial.items():
        assert v==[state['fingerprints'][str(i)][k][0] for i in (t,snap)]
    mid = OFFSETS[name]+DURATION
    marks = {t,t+CLOCK,mid,mid+CLOCK,N}
    log = {}
    applied = [0,0]
    online = np.empty((N-t,128,2),dtype=np.float32)

    def save(n):
        fingerprint = log[str(n)] = eb.fingerprints(pair)
        assert fingerprint['steps']==[a+b for a,b in zip(initial['steps'],applied)]
        if arm=='Skip':
            for k in initial:
                assert fingerprint[k][1]==initial[k][1]
        if applied[0]==n-t and str(n) in state['fingerprints']:
            for k in initial:
                assert fingerprint[k][0]==state['fingerprints'][str(n)][k][0]
        torch.save(eb.fork.model_state(*pair),folder/f'{n:05}.pt')
        if n in (mid,N):
            frozen = lr.inspect(pair[0],held)
            assert eb.fingerprints(pair)==fingerprint
            np.save(folder/f'test_{n:05}.npy',frozen)

    print(order,name,arm,t,snap,'start',flush=True)
    save(t)
    started = time.monotonic()
    for i in range(t,N):
        raw,idx = step(pair,train[i],arm)
        online[i-t] = raw
        if applied[0]==i-t:
            np.testing.assert_array_equal(baseline[i],raw[:,0])
        if idx is not None:
            applied[idx] += 1
        if i+1 in marks:
            save(i+1)
        if (i+1)%4096==0:
            print(order,name,arm,i+1,applied,round(time.monotonic()-started,1),flush=True)
    np.save(folder/'online.npy',online)
    code = {Path(m.__file__).name:te.digest(Path(m.__file__).read_bytes())
            for m in list(sys.modules.values()) if getattr(m,'__file__',None)
            and Path(m.__file__).resolve().parent==DEV}
    meta = dict(order=order,case=name,arm=arm,alarm=t,snapshot=snap,fingerprints=log,
                data=state['data'],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                cuda=torch.version.cuda,seed=eb.SEED,code=code,source=subprocess.check_output(
                    ['git','rev-parse','HEAD'],cwd=DEV,text=True).strip())
    (folder/'state.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    folder.rename(root/arm)


def main(base,up,out,order):
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert order in ('SG','GS')
    te.configure()
    x, tests, swap = inputs(base)
    held = torch.as_tensor(tests,dtype=torch.long,device='cuda')
    for name in OFFSETS:
        rows = exchanged(x,swap,name)
        history = source(up,order,name,rows,tests)
        if history is None:
            continue
        train = torch.as_tensor(rows[HISTORY:],dtype=torch.long,device='cuda')
        for arm in ARMS:
            if not (out/order/name/arm/'state.json').exists():
                learn(up,out,order,name,arm,history,train,held)


if __name__=='__main__':
    main(*(Path(p) for p in sys.argv[1:4]),sys.argv[4])
