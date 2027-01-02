"""F631. Store every graph operation, then reproduce past searches on disk snapshots."""
import json
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter_ns

import numpy as np

from .audit import load, log, require, save
from .campaign import verify
from .graph_gate import SIZES, WIDTHS, available, check_answer, inputs, trusted
from .graph_index import Index, scan
from .model import digest


def rss():
    return getrusage(RUSAGE_SELF).ru_maxrss * 1024  # Linux


def fields(result):
    ids,dist,reads,ns = result
    return dict(ranking=ids,distances=dist,reads=reads,ns=ns)


def write(stream,**row):
    print(json.dumps(row,separators=(",",":"),allow_nan=False),file=stream)


def live(out,x,cues):
    stats = np.empty((len(x),2),dtype=np.int64)
    before = rss()
    tree = Index(out,len(x))
    snapshots = []
    begin = 0
    with (out/"results.jsonl").open("x") as stream:
        for s,n in enumerate(SIZES):
            for i in range(begin,n):
                # No query, target or later row enters the index at this time.
                stats[i] = tree.add(i,x[i])
                if (i+1)%16384==0:
                    print("writes",i+1,"timed s",stats[:i+1,1].sum()/1e9,flush=True)
            require(not stats[0,0] and np.all(stats[1:n,0]>0) and np.all(stats[:n,1]>0),
                    "missing addition")
            for i,q in enumerate(cues[:available(n)]):
                offset = (s+i)%4
                entries = {}
                for ef in WIDTHS[offset:]+WIDTHS[:offset]:
                    entries[f"H{ef}"] = fields(tree.search(q,ef))
                write(stream,n=n,i=i,**entries)
            stream.flush()
            path = out/f"snapshot_{n}.bin"
            require(not path.exists(),"new snapshot")
            t = perf_counter_ns()
            tree.save(path)
            save_ns = perf_counter_ns()-t
            require(path.stat().st_size==tree.size_bytes,"snapshot size")
            snapshots.append(dict(n=n,level=tree.level,bytes=tree.size_bytes,save_ns=save_ns,
                                  peak_rss=rss(),initial_rss=before,sha256=digest(path)))
            save(out/"snapshots.json",snapshots)
            print("saved",n,"additions",int(stats[:n,0].sum()),"comparisons",flush=True)
            begin = n
    tree.close()
    np.save(out/"inserts.npy",stats)


def replay(out,x,cues):
    snaps = load(out/"snapshots.json")
    require([s["n"] for s in snaps]==list(SIZES),"incomplete build")
    rows = log(out/"results.jsonl")
    nqueries = checks = 0
    error = 0.
    for snap in snaps:
        n = snap["n"]
        path = out/f"snapshot_{n}.bin"
        require(digest(path)==snap["sha256"], "changed snapshot")
        tree = Index(out,len(x),path=path)
        require(tree.size_bytes==snap["bytes"] and tree.level==snap["level"],"reload")
        for i,q in enumerate(cues[:available(n)]):
            row = next(rows)
            require((row["n"],row["i"])==(n,i),"incomplete search")
            for ef in WIDTHS:
                ans = tree.search(q,ef)
                error = max(error,check_answer(x[:n],q,ans))
                found = row[f"H{ef}"]
                require(ans[:3]==(found["ranking"],found["distances"],found["reads"]) and
                        found["ns"]>0,("replay",n,i,ef))
                checks += 1
            nqueries += 1
        tree.close()
        print("recovered",n,flush=True)
    require(next(rows,None) is None and nqueries==6296 and checks==4*nqueries, "query coverage")
    # Native precision reference only. Never available to any timed graph operation.
    with (out/"native.jsonl").open("x") as stream:
        for i,q in enumerate(cues):
            ans = scan(out,x,q)
            require(ans[2]==len(x),"complete native comparison")
            error = max(error,check_answer(x,q,ans))
            write(stream,n=len(x),i=i,**fields(ans))
            if (i+1)%128==0:
                print("native scans",i+1,flush=True)
    files = ("results.jsonl","native.jsonl","inserts.npy","snapshots.json")
    save(out/"replay.json",dict(queries=nqueries,checks=checks,max_error=error,
                                files={p:digest(out/p) for p in files}))


if __name__=="__main__":
    prior,out,spec,archive = map(Path,sys.argv[2:])
    trusted(out,archive)
    verify(out,spec)
    x,cues,_ = inputs(prior)
    require(sys.argv[1] in ("live","replay"),"mode")
    (live if sys.argv[1]=="live" else replay)(out,x.copy(),cues.copy())
