"""F455. Time the same append and query workloads in three orders."""
from time import perf_counter

import numpy as np

import runfair_tree as tree
import runstream_tree as rt
from padfold_probe import canonical
from subword_common import fingerprint

eq = np.testing.assert_array_equal
ORDERS = (tree.BASE,tree.BASE[::-1],tree.BASE[2:]+tree.BASE[:2])
LIVE = (2,383,767,768,1153,6143,6144,6145,12288,12289,21505,24575)


def readiness(index,stop,v,reverse):
    if stop not in LIVE:
        return {}
    q = v[:8]
    path,visits,final = index.search(q[::-1] if reverse else q)
    assert visits.max()<stop
    return {f'live{stop}-{k}':v[::-1] if reverse else v for k,v in
            zip(('path','visits','final'),(path,visits,final),strict=True)}


def capture(index,queries,ids,rules):
    path,visits,final = tree.search(index,queries[ids],rules)
    return dict(path=np.array(fingerprint(canonical(path,ids))),
                visited=canonical(visits,ids),final=canonical(final,ids),
                rules=np.empty((0,3),'<i4') if rules is None else rules)


def snapshot(index):
    n = index.n//3
    parts = [index.layers[h][:(n+(1<<h)-1)>>h] for h in range(rt.height(index.n)-1,-1,-1)]
    return dict(order=index.ids[:n].copy(),summary=np.vstack(parts),
                frontier=np.array([(s,m) for s,m,_ in index.live()],dtype='<i4'))


def trial(name,turn,text,key,v,ids,verify):
    keep = turn==0
    times,ledger,queries,frames,stops,live = [],[],{},{},{},{}
    begin = perf_counter()
    index = tree.make(name)
    initial = perf_counter()-begin
    # Check interleaved queries in a separate replay so they cannot affect
    # the timing of the 64 measured flushes.
    if keep and name in ('Catch','Pages'):
        scratch = tree.make(name)
        for stop in LIVE:
            for j in range(scratch.n,stop):
                scratch.append(text[j],key[j])
            live.update(readiness(scratch,stop,v,verify))
            eq(scratch.text[:stop],text[:stop],strict=True)
            eq(scratch.key[:stop],key[:stop],strict=True)
    for end in range(rt.BLOCK,rt.SIZE+1,rt.BLOCK):
        begin = perf_counter()
        for j in range(index.n,end):
            work = index.append(text[j],key[j])
        times.append(perf_counter()-begin)
        ledger.append([work[k] for k in rt.FIELDS])
        if keep:
            live[f'wave{end//rt.BLOCK}'] = np.array([(s,m) for s,m,_ in index.live()],dtype='<i4')
        if end not in tree.STOPS:
            continue
        if keep:
            eq(index.key[:end],key[:end],strict=True)
            eq(index.text[:end],text[:end],strict=True)
            stops[end] = snapshot(index)
        arms = [name,tree.FAIR[name]] if name in tree.FAIR else [name]
        if turn==1:
            arms.reverse()
        queries[str(end)] = {}
        for arm in arms:
            start = perf_counter()
            rules = tree.quotas(index) if arm!=name else None
            if not verify:
                _ = tree.search(index,v[:256],rules)
                queries[str(end)][arm] = perf_counter()-start
            if keep:
                frames[end,arm] = capture(index,v,ids,rules)
    live['ledger'] = np.asarray(ledger,'<i8')
    return frames,stops,live,dict(initial=initial,times=times,queries=queries)


def measure(text,key,v,ids,verify):
    if not verify:
        for name in ('Log','Align','Pages'):
            warm = tree.make(name)
            for j in range(tree.PAGE+2*rt.BLOCK):
                warm.append(text[j],key[j])
            tree.search(warm,v[:256],tree.quotas(warm))
            warm.search(v[:256])
    frames,snapshots,traces,series = {},{},{},[]
    for turn,order in enumerate(ORDERS[:1] if verify else ORDERS):
        stats = {}
        for name in order:
            arr,stops,live,timing = trial(name,turn,text,key,v,ids,verify)
            if turn==0:
                frames.update(arr)
                snapshots[name],traces[name] = stops,live
            else:
                eq(traces[name]['ledger'],live['ledger'])
            stats[name] = timing
            print('Checked',turn+1,name,flush=True)
        series.append(stats)
    return frames,snapshots,traces,series
