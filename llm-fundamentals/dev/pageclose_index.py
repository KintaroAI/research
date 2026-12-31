"""F460. Close a bounded number of balanced content levels over immutable records."""
from time import perf_counter

import numpy as np

import pageclose_panel as panel
import runfair_bench as previous
import runfair_tree
import runstream_tree as rt
from subword_common import fingerprint

eq = np.testing.assert_array_equal
SIZE = rt.SIZE
ARMS = (*panel.ARMS,'Static')
ORDERS = (ARMS,ARMS[::-1],ARMS[2:]+ARMS[:2])


class Bounded(runfair_tree.Eager):
    def __init__(self,cap):
        super().__init__('Pages')
        assert cap in (16,32)
        self.cap = cap

    def _join(self,stack,work):
        # All non-closure ranges are linked by the original chronological
        # bridge rule. The parent class closes 16 and only 16 by default.
        start,n,_ = stack[-2]
        if n*2//rt.BLOCK not in (8,self.cap):
            return super()._join(stack,work)
        s,m,_ = stack[-1]
        assert start+n==s and m==n and start%(2*n)==0
        total = self._write(start,2*n,work)
        work['rebuilt'] += 1
        stack[-2:] = [(start,2*n,total)]


def make(arm):
    if arm=='Static':
        return rt.Index(arm)
    if arm in ('Pages','Catch'):
        return runfair_tree.Eager(arm)
    assert arm in ('Half','Cap')
    return Bounded(16 if arm=='Half' else 32)


def update(index,text,key,wave):
    for j in range(index.n,wave*rt.BLOCK):
        work = index.append(text[j],key[j])
    return work


def capture(index,queries,ids):
    path,visits,final = index.search(queries[ids])
    n = len(queries)
    state = previous.snapshot(index)
    state.pop('frontier')
    state.update(path=np.array(fingerprint(panel.restore(path,ids,n))),
                 visited=panel.restore(visits,ids,n),final=panel.restore(final,ids,n))
    return state


def trial(text,key,v,ids,name,timed,retain):
    packets,records,builds,searches = {},[],[],{}
    start = perf_counter()
    index = make(name)
    initial = perf_counter()-start
    for k in ([64] if name=='Static' else range(1,65)):
        start = perf_counter()
        work = index.static(text,key) if name=='Static' else update(index,text,key,k)
        builds.append(perf_counter()-start)
        records.append([work[field] for field in rt.FIELDS])
        if k not in panel.STOPS:
            continue
        if timed:
            begin = perf_counter()
            _ = index.search(v[:256])
            searches[str(k)] = perf_counter()-begin
        if retain:
            n = k*rt.BLOCK
            eq(index.text[:n],text[:n],strict=True)
            eq(index.key[:n],key[:n],strict=True)
            packets[k,name] = capture(index,v,ids)
    return packets,np.array(records,'<i8'),dict(initial=initial,build=builds,query=searches)


def measure(text,key,v,ids,verify):
    frames,ledger,timings = {},{},[]
    if not verify:
        state = make('Cap')
        for wave in range(1,17):
            update(state,text,key,wave)
        state.search(v[:256])
    for turn,arms in enumerate(ORDERS[:1] if verify else ORDERS):
        row = {}
        for name in arms:
            packets,work,t = trial(text,key,v,ids,name,not verify,turn==0)
            row[name] = t
            if turn==0:
                frames.update(packets)
                ledger[name] = work
            else:
                eq(ledger[name],work,strict=True)
            print('Built',name,'round',turn+1,flush=True)
        timings.append(row)
    check_views(frames)
    return frames,ledger,timings


def same(wave):
    # A four-chunk remainder is split only by Catch. At 60 this follows
    # a closed half-page, so neither pair is required to coincide globally.
    pairs = []
    if wave in (52,64):
        pairs.append(('Half','Pages'))
    if wave in (56,64):
        pairs.append(('Cap','Catch'))
    return pairs


def check_views(frames):
    for k in panel.STOPS:
        for a,b in same(k):
            for label,values in frames[k,a].items():
                eq(values,frames[k,b][label],strict=True)
        if k in (52,60):
            count = (k-4)*panel.BLOCK//3
            eq(frames[k,'Cap']['order'][:count],frames[k,'Catch']['order'][:count],strict=True)
