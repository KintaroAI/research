"""F578. Count all dictionary reads, including missed probes, with paired native timing."""
import os
import time
import numpy as np
from recsa_pairstop_index import NAMES,COLUMNS


def measure(methods,reference,cpu):
    # Preallocate all outputs outside timing. Every call fills them completely.
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0,{cpu})
    ns = np.empty((8,4,2),'i8')
    try:
        assert os.sched_getaffinity(0)=={cpu}
        for name in NAMES:
            methods[name]()
        for r in range(8):
            for at in range(4):
                j = (r+at)%4
                name = NAMES[j]
                call = methods[name]
                wall = time.perf_counter_ns()
                stamp = time.thread_time_ns()
                actual = call()
                work = time.thread_time_ns()-stamp
                elapsed = time.perf_counter_ns()-wall
                ns[r,j] = elapsed,work
                for item,old in zip(actual,reference[name],strict=True):
                    np.testing.assert_array_equal(item,old)
    finally:
        os.sched_setaffinity(0,before)
    assert (ns>0).all()
    return ns


def timed(raw):
    assert raw.shape==(2,8,4,2) and (raw>0).all()
    rows = raw.reshape(-1,4,2).astype(float)
    wall,cpu = rows[:,:,0],rows[:,:,1]
    return {name:dict(milliseconds=np.median(wall[:,j])/1e6,lo=wall[:,j].min()/1e6,
                      hi=wall[:,j].max()/1e6,ratio=np.median(wall[:,j]/wall[:,0]),
                      thread=np.median(cpu[:,j])/1e6,relative=np.median(cpu[:,j]/cpu[:,0]),
                      share_min=np.min(cpu[:,j]/wall[:,j]),share=np.median(cpu[:,j]/wall[:,j]))
            for j,name in enumerate(NAMES)}


def section(raw,method):
    values = raw.astype('i8')
    address = 3 if method in ('Compact','Both') else 4
    traffic = 4*(values[:,3]+values[:,5])+2*values[:,4]+address*values[:,6]
    return {name:[int(v.sum()),int(v.max())] for name,v in zip((*COLUMNS,'bytes'),
            [*values.T,traffic],strict=True)}


def decision(space,pooled):
    size = [sum(a[1].values())/sum(a[0].values()) for a in space]
    p,q = pooled['Both'],pooled['Original']
    reach = p['probes'][0]/q['probes'][0]
    traffic = p['bytes'][0]/q['bytes'][0]
    state = 'success' if max(size)<=.65 and reach<=.7 and traffic<=1 else 'negative'
    return dict(decision=state,size=size,probes=reach,traffic=traffic)


def summarize(raw,storage,timing):
    policies = {}
    for k in NAMES:
        counts = raw[k]
        assert counts.shape==(2,6144,8)
        for name,group in [('pooled',counts),('earlier',counts[:,:3072]),('later',counts[:,3072:]),
                           ('first',counts[0]),('second',counts[1])]:
            policies.setdefault(name,{})[k]=section(group.reshape(-1,8),k)
    return dict(**decision(storage,policies['pooled']),work=policies,space=storage,time=timed(timing))
