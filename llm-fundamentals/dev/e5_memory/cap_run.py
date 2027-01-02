"""F639. Append-only graph with separate stock trace and construction controls."""
from contextlib import closing
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from .audit import load, log, require, save
from .campaign import verify
from .cap_gate import open_stock, pinned
from .cap_index import FIELDS, Index
from .cap_replay import replay
from .graph_gate import SIZES, available, inputs
from .graph_run import rss, write
from .model import digest


def fields(answer):
    ids,dist,stats = answer
    return dict(ranking=ids,distances=dist,**stats)


def append(tree,rows,stats):
    start = tree.n
    for i,row in enumerate(rows,start):
        cost = tree.add(i,row)
        stats[i] = tuple(cost[k] for k in FIELDS)
        if (i+1)%16384==0:
            print("inserted",i+1,"charged",stats[:i+1,0].sum(),flush=True)


def search(tree,base,q,i):
    # Alternate the timing order. Each result is from an independent request.
    if i%2==0:
        bounded = tree.query(q)
    if i%3==0:
        same = base.query(q)
    full,cut = base.stock_probe(q)
    if i%3!=0:
        same = base.query(q)
    if i%2!=0:
        bounded = tree.query(q)
    return dict(H32=fields(full),Cut=fields(cut),Same=fields(same),Bound=fields(bounded))


def snapshot(out,tree):
    path = out/f"snapshot_{tree.n}.bin"
    before = perf_counter_ns()
    tree.save(path)
    elapsed = perf_counter_ns()-before
    stats = tree.stats
    require(stats["size_bytes"]==path.stat().st_size,"snapshot size")
    return dict(**stats,bytes=stats["size_bytes"],save_ns=elapsed,peak_rss=rss(),sha256=digest(path))


def build(out,stock,x,cues,meta):
    snapshots = []
    stats = np.empty((len(x),len(FIELDS)),dtype=np.int64)
    with closing(Index(out,len(x))) as tree, (out/"results.jsonl").open("x") as stream:
        for n,m in zip(SIZES,meta,strict=True):
            append(tree,x[tree.n:n],stats)
            require(tree.n==n,"unexpected size")
            with closing(open_stock(out,stock,m)) as base:
                for i,q in enumerate(cues[:available(n)]):
                    write(stream,n=n,i=i,**search(tree,base,q,i))
                stream.flush()
                print("queries",n,available(n),"process peak bytes",rss(),flush=True)
            snapshots.append(snapshot(out,tree))
            save(out/"snapshots.json",snapshots)
    np.save(out/"inserts.npy",stats)


def run(mode,prior,stock,out,spec,archive):
    verify(out,spec)
    snaps = pinned(stock,archive)
    x,cues,_ = inputs(prior)
    start = perf_counter_ns()
    if mode=="live":
        build(out,stock,x,cues,snaps)
    else:
        require(mode=="replay","mode")
        replay(out,stock,x,cues,list(log(out/"results.jsonl")))
    print(mode,"including snapshots and checks",(perf_counter_ns()-start)/1.e9,"seconds",flush=True)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
