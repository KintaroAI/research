"""F451. Time actual admissions, bridge maintenance and the same 256-query reads."""
from time import perf_counter

import numpy as np

from padfold_probe import canonical
import runstream_tree as rt
from subword_common import fingerprint

eq = np.testing.assert_array_equal
# Three orders ensure each competitor runs in different positions.
ORDERS = (rt.ARMS,rt.ARMS[::-1],rt.ARMS[2:]+rt.ARMS[:2])
LIVE = (2,383,385,767,769,1151,1152,1153,24191,24192,24193,24575)
NQ = 256


def _probe(index,vectors):
    path,visited,final = index.search(vectors)
    assert visited.max()<index.n and visited.min()>=0
    assert np.all((visited[:,:,None]==final[:,None]).any(1))
    return path,visited,final


def live_prefix(text,key,v,kind,reverse):
    """Interleave reads inside chunks, just before and after small and large carries."""
    index = rt.Index(kind)
    v = v[:8]
    result = {}
    for stop in LIVE:
        for j in range(index.n,stop):
            index.append(text[j],key[j])
        probe = _probe(index,v[::-1] if reverse else v)
        for k,value in zip(('path','visited','final'),probe,strict=True):
            result[f'{stop}-{k}'] = value[::-1] if reverse else value
        start = stop//rt.BLOCK*rt.BLOCK
        if start!=stop:
            ids = np.arange(start,stop)
            eq(probe[1][:,-len(ids):],np.tile(ids,(8,1)))
        eq(index.key[:stop],key[:stop],strict=True)
        eq(index.text[:stop],text[:stop],strict=True)
    return result


def _store_snapshot(result,index,v,ids):
    path,visits,final = _probe(index,v)
    a = str(index.n)+'-'
    result[a+'order'],result[a+'summary'] = index.snapshot()
    result[a+'path'] = np.array(fingerprint(canonical(path,ids)))
    result[a+'visited'] = canonical(visits,ids)
    result[a+'final'] = canonical(final,ids)


def _timed_search(index,v):
    begin = perf_counter()
    path,_,_ = index.search(v[:NQ])
    elapsed = perf_counter()-begin
    assert len(path)==NQ
    return elapsed


def trial(text,key,v,ids,kind,collect,timed):
    """Do not charge copying arrays to the audit archive as maintenance or search."""
    ledger,result,ticks,reads = [],{},[],[]
    if kind!='Static':
        begin = perf_counter()
        index = rt.Index(kind)
        init = perf_counter()-begin
    else:
        init = 0.
    n = 0
    for stop in rt.SNAPSHOTS:
        if kind=='Static':
            begin = perf_counter()
            index = rt.Index(kind,stop)
            count = index.static(text[:stop],key[:stop])
            ticks.append(perf_counter()-begin)
            ledger.append(count)
        else:
            for end in range(n+rt.BLOCK,stop+1,rt.BLOCK):
                begin = perf_counter()
                for j in range(end-rt.BLOCK,end):
                    count = index.append(text[j],key[j])
                ticks.append(perf_counter()-begin)
                ledger.append(count)
                assert index.n==end and count is not None
                if collect:
                    result[f'wave{end//rt.BLOCK}'] = np.array(
                        [(s,m) for s,m,_ in index.live()],dtype='i4')
        n = stop
        if timed:
            reads.append(_timed_search(index,v))
        if collect:
            eq(index.text[:stop],text[:stop],strict=True)
            eq(index.key[:stop],key[:stop],strict=True)
            _store_snapshot(result,index,v,ids)
    result['ledger'] = np.array([[c[k] for k in rt.FIELDS] for c in ledger],dtype='i8')
    return result,index.space(),dict(initial=init,waves=ticks,queries=reads)


def measure(text,key,v,ids,verify):
    """One payload per arm. Untimed replay uses the opposite order of queries."""
    assert len(text)==len(key)==rt.SIZE
    frames,spaces,time = {},{},[]
    if not verify:
        # Touch representative projection, matching and scoring paths before the clock.
        warm = rt.Index('Align',rt.BLOCK*4)
        for j in range(3*rt.BLOCK):
            warm.append(text[j],key[j])
        _timed_search(warm,v)
    for i,arms in enumerate(ORDERS[:1] if verify else ORDERS):
        part = {}
        for arm in arms:
            a,space,timing = trial(text,key,v[ids],ids,arm,i==0,not verify)
            if i==0:
                frames[arm] = a
                spaces[arm] = space
            else:
                eq(a['ledger'],frames[arm]['ledger'])
                assert space==spaces[arm]
            part[arm] = timing
            print('Index',i+1,arm,'complete',flush=True)
        time.append(part)
    for name in rt.ONLINE:
        frames[name].update(live_prefix(text,key,v,name,verify))
    return frames,spaces,time
