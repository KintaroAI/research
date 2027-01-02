"""F655. Freeze and replay two F652 policies on immutable original-order prefixes."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .audit import load, log, require, save
from .cap_cost import draws
from .cap_index import Index, budget
from .cap_replay import match, rescore
from .cap_run import fields
from .deferred import query, top4
from .deferred_verify import verify as verify_walk
from .edge_geometry import _adjacency
from .graph_gate import SIZES, available
from .growth_gate import FILES, HASHES
from .model import digest
from .pending import check_prefix
from .pending_run import Trace, manifest


N = SIZES[-1]
ARMS = ("Pending","Deferred")
PREFIXES = {"Cheap":SIZES,"Path":(N,)}


class Calls(Trace):
    def __init__(self,n):
        capacity = available(n)*budget(n)
        self.offsets = [0]
        self.levels = np.empty(capacity,np.int8)
        self.ids = np.empty(capacity,np.int32)
        self.distances = np.empty(capacity,np.float32)
        self.events = np.empty((capacity,9),np.int32)


def baseline(src,n):
    """Bound refers to the original beam on this graph (F642 calls it Path)."""
    rows = [r for r in log(src/"results.jsonl") if r["n"]==n]
    require([r["i"] for r in rows]==list(range(available(n))),"baseline order")
    return [r["Bound"] for r in rows]


def read(folder,arm):
    with np.load(folder/(arm+".npz"),allow_pickle=False) as data:
        return dict(data)


def same_endpoint(folder,ref):
    """All calls, distances, queue events and work must reproduce F652 exactly."""
    current,saved = (load(f/"records.json") for f in (folder,ref))
    require(len(current)==len(saved)==available(N),"endpoint coverage")
    for i,(row,old) in enumerate(zip(current,saved,strict=True)):
        require(row["i"]==old["i"]==i and row["semantic"]==old["semantic"],"endpoint order")
        for a in ARMS:
            work = row[a]["answer"].copy()
            answer = work.pop("ranking"),work.pop("distances"),work
            match(old[a]["answer"],answer,N,i,a)
            require(row[a]["extra"]==old[a]["extra"],(a,i,"F652 counters"))
    counts = {}
    for a in ARMS:
        actual,previous = read(folder,a),read(ref,a)
        require(actual.keys()==previous.keys() and all(
            actual[k].shape==v.shape and actual[k].dtype==v.dtype and actual[k].tobytes()==v.tobytes()
            for k,v in previous.items()),(a,"F652 trace changed"))
        counts[a] = len(actual["ids"])
    return counts


def capture(out,folder,src,path,x,cues):
    n = len(x)
    old = baseline(src,n)
    saved = {a:Calls(n) for a in ARMS}
    rows = []
    with closing(Index(out,n,path=path)) as tree:
        stats = tree.stats
        checked = tree.audit(x)
        require(stats["n"]==tree.n==checked["n"]==checked["reachable"]==n and
                stats["edges"]==checked["checked"] and stats["chain_edges"]==2*(n-1),
                "snapshot or input coverage")
        for i,(q,b) in enumerate(zip(cues,old,strict=True)):
            # This exact historical beam is a control, outside both policy bills.
            ref = tree.query(q,trace=True)
            prefix = tree.trace
            match(b,ref,n,i,"Bound")
            row = dict(i=i)
            calls = {}
            for a in (ARMS if i%2==0 else ARMS[::-1]):
                result = query(tree,q,a)
                answer,trace,events,extra = result
                if a=="Pending":
                    check_prefix(result,ref,prefix)
                upper = b["upper"]
                require(answer[2]["upper"]==upper and trace[:upper+1]==prefix[:upper+1] and
                        answer[2]["budget"]==budget(n)==352+94*max(0,n.bit_length()-11),
                        (n,i,a,"descent or cap"))
                saved[a].append(trace,events)
                row[a] = dict(answer=fields(answer),extra=extra)
                calls[a] = trace
            length = min(map(len,calls.values()))
            row["matched"] = dict(reads=length,**{a:top4(calls[a],length)[0] for a in ARMS})
            before = row["Deferred"]["extra"]["semantic_prefix_reads"]
            row["semantic"] = top4(calls["Deferred"],before)[0]
            rows.append(row)
        require(stats==tree.stats,"graph changed during reads")
    save(folder/"records.json",rows)
    for a in ARMS:
        saved[a].save(folder/(a+".npz"))
    return dict(stats=stats,queries=len(rows),audit=checked,bound_reads=sum(r["reads"] for r in old))


def replay(folder,path,x,cues):
    n = len(x)
    adj = _adjacency(path)
    rows = load(folder/"records.json")
    require(len(adj)==n and [r["i"] for r in rows]==list(range(len(cues))),"query coverage")
    height = np.array([min(h,(i.bit_length()-1)//4) for i,h in enumerate(draws(n),1)])
    entry = int(np.argmax(height))
    stats = {}
    for a in ARMS:
        t = read(folder,a)
        records = [r[a] for r in rows]
        bill = verify_walk(t,records,adj,policy=a)
        require((t["ids"][t["offsets"][:-1]]==entry).all() and
                (t["levels"]<=height[t["ids"]]).all(),"seeded entry or levels")
        distinct = 0
        maximum = 0.
        for i,r in enumerate(rows):
            work = r[a]["answer"]
            require(work["level"]==height[entry] and work["budget"]==budget(n),"prefix cap")
            span = slice(*t["offsets"][i:i+2])
            trace = [(l,-1,j,d) for l,j,d in zip(t["levels"][span].tolist(),
                     t["ids"][span].tolist(),t["distances"][span].tolist(),strict=True)]
            err,count = rescore(x,cues[i],[(work["ranking"],work["distances"],work)],[trace])
            maximum = max(maximum,err)
            distinct += count
            limit = min(r[k]["answer"]["reads"] for k in ARMS)
            require(limit==r["matched"]["reads"] and top4(trace,limit)[0]==r["matched"][a],
                    "matched call ranking")
            if a=="Deferred":
                before = r[a]["extra"]["semantic_prefix_reads"]
                require(top4(trace,before)[0]==r["semantic"],"before first rescue")
        stats[a] = dict(**bill,max_error=maximum,distinct=distinct,
                        unpacked_bytes=sum(v.nbytes for v in t.values()),
                        packed_bytes=(folder/(a+".npz")).stat().st_size)
    return stats


def worker(mode,g,n,prior,src,deferred,out,pin):
    start = perf_counter()
    folder = out/g/str(n)
    path = src/f"snapshot_{n}.bin"
    require(digest(path)==pin,(g,n,"changed snapshot"))
    x = np.load(prior/"stream.npy",mmap_mode="r",allow_pickle=False)[:n]
    cues = np.load(prior/"cues.npy",mmap_mode="r",allow_pickle=False)[:available(n)]
    if mode=="live":
        folder.mkdir(parents=True)
        result = capture(out,folder,src,path,x,cues)
        if n==N:
            result["endpoint"] = same_endpoint(folder,deferred/g/"original")
    else:
        result = replay(folder,path,x,cues)
    require(digest(path)==pin,"snapshot changed during replay")
    files = {str((folder/name).relative_to(out)):digest(folder/name)
             for name in ("records.json",*(a+".npz" for a in ARMS))}
    seconds = perf_counter()-start
    print(mode,g,n,round(seconds,2),flush=True)
    return dict(result=result,seconds=seconds,files=files,snapshot=pin)


def run(mode,prior,cap,edge,deferred,out,spec):
    from .walk_gate import verify

    gate = verify(prior,cap,edge,deferred,out,spec)
    start = perf_counter()
    target = out/(mode+".json")
    require(mode in ("live","replay") and not target.exists(),"fresh execution")
    require(tuple(digest(prior/f) for f in FILES)==HASHES,"frozen F624 inputs")
    if mode=="replay":
        manifest(out,"live")
    roots = dict(Cheap=cap,Path=edge/"original")
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn")) as pool:
        jobs = {f"{g}/{n}":pool.submit(worker,mode,g,n,prior,roots[g],deferred,out,
                                      gate["snapshots"][g][str(n)])
                for g,sizes in PREFIXES.items() for n in sizes}
        records = {k:job.result() for k,job in jobs.items()}
    files = {f:h for r in records.values() for f,h in r["files"].items()}
    if mode=="replay":
        require(files==manifest(out,"live")["files"],"recording changed")
        files["live.json"] = digest(out/"live.json")
    save(target,dict(mode=mode,seconds=perf_counter()-start,files=files,records=records))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
