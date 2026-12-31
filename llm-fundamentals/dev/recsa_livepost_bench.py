"""F562. Measure individual arrivals and their lookups from identical prefixes."""
from time import perf_counter_ns

import numpy as np

from recsa_fastpost_index import check
from recsa_livepost_index import new,MODES
from subword_common import fingerprint

STOPS=(1024,4096,16384,49152)
WINDOW=128
FIELDS=('pool','scores','work')
eq=np.testing.assert_array_equal


def orders():
    return [seq[i:]+seq[:i] for seq in (MODES,MODES[::-1]) for i in range(3)]


def combine(rows):
    return {k:np.concatenate([d[k] for d in rows]) for k in rows[0]}


def storage(index):
    z=index.space()
    return {k:z[k] for k in ('rows','keys','links','obj','table','post','weights')}


def trial(libs,mode,x,letters,queries,n):
    store=new(libs,mode,x,letters)
    begin=n-WINDOW
    store.grow(begin)
    prior=storage(store)
    entries=[]
    for i in range(WINDOW):
        item=begin+i+1
        q=queries[i:i+1]
        start=perf_counter_ns()
        writes=store.grow(item)
        after=perf_counter_ns()
        result=store.query(q)
        done=perf_counter_ns()
        entries.append((writes,result,after-start,done-after))
    rows=combine([e[1] for e in entries])
    ins=[v[2] for v in entries]
    read=[v[3] for v in entries]
    assert len(ins)==len(read)==WINDOW and min(ins)>0 and min(read)>0
    if mode=='Original':
        # The unchanged F550 Python wrapper evaluates its range(1,n+1) exactly once.
        assert all(v[0] is None for v in entries) and 'calls' not in rows
        count=sum(range(begin+1,n+1))
        lookup=0
    else:
        observed=[v[0] for v in entries]
        eq(observed,np.arange(begin+1,n+1) if mode=='Eager' else np.zeros(WINDOW))
        count=sum(observed)
        lookup=int(rows['calls'].sum())
        if mode=='Query':
            assert (rows['calls']<=rows['work'][:,0]).all() and rows['calls'].max()<=191
        else:
            assert lookup==0
    status=dict(insert=ins,query=read,insert_calls=count,query_calls=lookup,
                prior=prior,end=storage(store))
    return rows,status


def window(libs,x,letters,q,n,verify):
    baseline=None
    rounds=[]
    # Verification repeats the complete sequence and all three methods once,
    # leaving the original six rounds as the only timing evidence.
    for j,order in enumerate([MODES]+([] if verify else orders())):
        times={}
        for mode in order:
            rows,status=trial(libs,mode,x,letters,q,n)
            if baseline is None:
                baseline=rows
            check(rows,baseline)
            if mode=='Query':
                if j==0:
                    baseline['calls']=rows['calls']
                else:
                    eq(rows['calls'],baseline['calls'])
            times[mode]=status
        if j>0:
            rounds.append(dict(order=list(order),times=times))
    return baseline,dict(marks={k:fingerprint(v) for k,v in baseline.items()},rounds=rounds)


def summary(timings):
    report={}
    for panel in ('478','542'):
        sizes=report[panel]={}
        for stop in map(str,STOPS):
            paired=[timings[panel+str(b)][stop]['rounds'] for b in range(2)]
            values={}
            for mode in MODES:
                z=np.array([[[row['times'][mode][part] for part in ('insert','query')]
                            for row in run] for run in paired],dtype='i8')
                assert z.shape==(2,6,2,WINDOW)
                values[mode]=np.concatenate((z,z.sum(axis=2,keepdims=True)),axis=2)
            arms=sizes[stop]={}
            for m,a in values.items():
                entries=arms[m]={}
                for j,k in enumerate(('insert','query','total')):
                    ns=a[:,:,j,:]
                    rounds=ns.sum(axis=(0,2))
                    ratios={b:float(np.median(rounds/other[:,:,j,:].sum(axis=(0,2)))) for b,other in values.items()}
                    entries[k]=dict(ns=float(np.median(rounds)),p50=float(np.median(ns)),
                                    p99=float(np.percentile(ns,99)),peak=int(ns.max()),ratio=ratios)
    return report


def verdict(results,streams):
    speed={}
    for panel,sizes in results.items():
        q=sizes['49152']['Query']
        speed[panel]=(q['insert']['ratio']['Eager']<=.10 and q['query']['ratio']['Eager']<=1.20
                      and q['total']['ratio']['Original']<=.50)
    counts=all(v['insert_calls']==0 and v['max_calls']<=191 for v in streams.values())
    space=all(v['final'][k]<=v['cold'][k] for v in streams.values() for k in ('table','post','weights'))
    return dict(speed=speed,space=space,counts=counts,
                decision='success' if all(speed.values()) and space and counts else 'negative')
