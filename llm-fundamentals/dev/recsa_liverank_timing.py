"""F557. Charge each method for its own query encoding, features, transfers and reading."""
import os
from time import perf_counter,sleep,time

import numpy as np
import torch

from recsa_stream_bench import gpu
import recsa_stream_read as read
import recsa_sharedprice_read as reader
import recsa_liverank_select as route
from subword_common import fingerprint

ARMS=[('Recent','Recent')]+[(m,r) for m in route.MODES for r in ('Shared','Pointer')]
KEYS=['Recent' if r=='Recent' else m+'-'+r for m,r in ARMS]
eq=np.testing.assert_array_equal


def elapsed(mode,r,bank,index,cache,models,ranker,baseline):
    ix=bank['sample']
    q,y=bank['q'][ix],bank['y'][ix]
    x,key=bank['x'],bank['key']
    assert (cache is not None)==(mode=='Cached')
    torch.cuda.synchronize()
    start=perf_counter()
    if mode=='Recent':
        located=ranked=start
        records=sim=None
    else:
        v=read.encode(models[1],q)
        found=index.query(q)
        ids=found['pool'][:,:16]
        torch.cuda.synchronize()
        located=perf_counter()
        selected=route.select(mode,x,q,key,v,ids,models[1],ranker,cache)
        records,sim=selected['records'],selected['cos']
        torch.cuda.synchronize()
        ranked=perf_counter()
    cost=reader.run(models,r,q,y,records,sim)['cost']
    torch.cuda.synchronize()
    end=perf_counter()
    if mode!='Recent':
        eq(v,bank['v'][ix])
        for k,a in found.items():
            eq(a,bank['anchor']['lexical'][k][ix])
        route.check(mode,selected,bank['anchor'],ix)
    target='Recent' if r=='Recent' else route.archive_mode(mode)+'-'+r
    np.testing.assert_allclose(cost,bank['anchor']['cost'][target][ix],atol=2.e-11,rtol=0)
    np.testing.assert_allclose(cost,baseline[ix],atol=2.e-11,rtol=0)
    # A shorter scorer batch may differ at roundoff. Keep all differing values for CPU replay.
    changed=np.flatnonzero(cost!=baseline[ix])
    return dict(search=located-start,rank=ranked-located,reader=end-ranked,total=end-start,
                forecast=fingerprint(cost),changed=changed.tolist(),values=cost.ravel()[changed].tolist())


def measure(panels,stores,models,ranker):
    t=max(0.,float(os.getenv('F557_EARLIEST_TIMER','0'))-time())
    print('Complete. Timing delay in seconds',round(t,1),flush=True)
    if t:
        sleep(t)
    trace=dict(uuid=gpu(),rounds=[])
    print('Starting isolated timing.',flush=True)
    for j in range(-1,len(ARMS)):
        shift=max(j,0)
        order=list(range(shift,len(ARMS)))+list(range(shift))
        assert gpu()==trace['uuid']
        groups={}
        for tag,banks in panels.items():
            rows=groups[tag]={}
            for i in order:
                mode,r=ARMS[i]
                times=rows[KEYS[i]]=[]
                for b,bank in enumerate(banks):
                    index,cache,expected=stores[tag,b]
                    value=elapsed(mode,r,bank,index,cache if mode=='Cached' else None,
                                  models,ranker,expected[KEYS[i]])
                    times.append(value)
        assert gpu()==trace['uuid']
        if j>=0:
            trace['rounds'].append(dict(order=[KEYS[i] for i in order],data=groups))
        print('Completed timing round',j,flush=True)
    return trace


def summary(log):
    out={}
    for tag in ('478','542'):
        rows=out[tag]={k:{} for k in KEYS}
        for stage in ('search','rank','reader','total'):
            values={k:np.array([sum(r[stage] for r in t['data'][tag][k])
                    for t in log['rounds']]) for k in KEYS}
            for k,v in values.items():
                a=rows[k]
                a[stage]=[float(v.min()),float(np.median(v)),float(v.max())]
                if stage=='total':
                    family='Pointer' if k.endswith('Pointer') else 'Shared'
                    a['ratio']={name:float(np.median(v/values[name+'-'+family])) for name in route.MODES}
                    a['over_recent']=float(np.median(v/values['Recent']))
    return out


def verdict(results,storage):
    space=all(t['Recomputed']['halves']==0 and t['Cached']['halves']==24*2**20 and
              t['Recomputed']==t['Exact'] for t in storage.values())
    speed={k:v['Recomputed-Shared']['ratio']['Exact']<=1.25 for k,v in results.items()}
    return dict(space=space,speed=speed,decision='success' if space and all(speed.values()) else 'negative')
