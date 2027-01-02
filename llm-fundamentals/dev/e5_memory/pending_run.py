"""F649. Record target-blind walks, then rebuild the queues from immutable traces."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .audit import require,save,load
from .cap_index import Index,budget
from .cap_replay import match,rescore
from .cap_run import fields
from .dual_placement import N,QUERIES,orders
from .edge_geometry import _adjacency
from .graph_gate import inputs,reference
from .model import digest
from .pending import check_prefix,matched,query
from .pending_gate import verify,roots
from .pending_paths import analyze
from .pending_verify import verify as verify_walk
from .place_score import endpoint


ARMS = ("Pending","Shift")


class Trace:
    """Arrays in query order. Left ID is always -1, so store only the right one."""
    def __init__(self):
        n = QUERIES*budget(N)
        self.offsets = [0]
        self.levels = np.empty(n,np.int8)
        self.ids = np.empty(n,np.int32)
        self.distances = np.empty(n,np.float32)
        self.events = np.empty((n,8),np.int32)

    def append(self,trace,events):
        start = self.offsets[-1]
        stop = start+len(trace)
        block = slice(start,stop)
        levels,left,ids,distances = zip(*trace,strict=True)
        require(set(left)=={-1},"unexpected left ID")
        self.levels[block],self.ids[block],self.distances[block] = levels,ids,distances
        self.events[block] = events
        self.offsets.append(stop)

    def save(self,path):
        n = self.offsets[-1]
        np.savez_compressed(path,offsets=np.array(self.offsets,dtype=np.int64),
                            levels=self.levels[:n],ids=self.ids[:n],distances=self.distances[:n],
                            events=self.events[:n])


def capture(out,folder,path,src,cues):
    records = []
    saved = {a:Trace() for a in ARMS}
    old = endpoint(src)
    with closing(Index(out,N,path=path)) as tree:
        stats = tree.stats
        for i,q in enumerate(cues):
            ref = tree.query(q,trace=True)
            prefix = tree.trace
            match(old[i]["Bound"],ref,N,i,"Bound")
            row = dict(i=i)
            results = {}
            for a in ARMS if i%2==0 else reversed(ARMS):
                r = results[a] = query(tree,q,shift=a=="Shift")
                check_prefix(r,ref,prefix)
                saved[a].append(r[1],r[2])
                row[a] = dict(answer=fields(r[0]),extra=r[3])
            row["matched"] = matched(results["Pending"],results["Shift"])
            records.append(row)
        require(stats==tree.stats,"graph modified")
    save(folder/"records.json",records)
    for a in ARMS:
        saved[a].save(folder/(a+".npz"))
    return dict(stats=stats,queries=len(records))


def validate(folder,path,x,cues,targets):
    graph = _adjacency(path)
    rows = load(folder/"records.json")
    require([r["i"] for r in rows]==list(range(QUERIES)),"request IDs")
    report = {}
    for a in ARMS:
        records = [r[a] for r in rows]
        file = folder/(a+".npz")
        with np.load(file,allow_pickle=False) as z:
            t = dict(z)
        bill = verify_walk(t,records,graph,shift=a=="Shift")
        maximum = 0.
        distinct = 0
        for i,r in enumerate(records):
            p = r["answer"]
            span = slice(*t["offsets"][i:i+2])
            calls = [(l,-1,j,d) for l,j,d in zip(t["levels"][span].tolist(),
                     t["ids"][span].tolist(),t["distances"][span].tolist(),strict=True)]
            err,count = rescore(x,cues[i],[(p["ranking"],p["distances"],p)],[calls])
            maximum = max(maximum,err)
            distinct += count
        if a=="Pending":
            diagnosis = analyze(t,records,graph,targets)
            save(folder/"paths.json",diagnosis)
        report[a] = dict(**bill,max_error=maximum,distinct=distinct,
                         unpacked_bytes=sum(v.nbytes for v in t.values()),packed_bytes=file.stat().st_size)
    return report


def worker(mode,g,k,prior,out,src):
    start = perf_counter()
    folder = out/g/k
    path = src/f"snapshot_{N}.bin"
    pin = load(out/"qualification.json")["replay"][g][k]["sha256"]
    require(digest(path)==pin,"snapshot drift")
    x,cues,panel = inputs(prior)
    files = ["records.json","Pending.npz","Shift.npz"]
    if mode=="live":
        folder.mkdir(parents=True)
        result = capture(out,folder,path,src,cues)
    else:
        order = orders()[k]
        inv = np.argsort(order)
        refs = reference(prior)
        targets = {i:int(inv[r["support"][0]]) for i,r in enumerate(panel) if r["group"]=="old"
                   and r["support"][0] in refs[N,i]["Flat"]["ranking"]}
        require(len(targets)==580,"eligibility")
        result = validate(folder,path,x[order],cues,targets)
        files.append("paths.json")
    require(digest(path)==pin,"graph changed")
    seconds = perf_counter()-start
    print(mode,g,k,round(seconds,2),flush=True)
    paths = {str((folder/f).relative_to(out)):digest(folder/f) for f in files}
    return dict(result=result,seconds=seconds,files=paths,snapshot=pin)


def manifest(out,name):
    proof = load(out/(name+".json"))
    require(all(digest(out/f)==h for f,h in proof["files"].items()),("changed files",name))
    return proof


def run(mode,prior,stock,cap,dual,place,edge,out,spec,archive):
    verify(prior,stock,cap,dual,place,edge,out,spec,archive)
    target = out/(mode+".json")
    require(mode in ("live","replay") and not target.exists(),"new run expected")
    if mode=="replay":
        manifest(out,"live")
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn"),
                             max_tasks_per_child=1) as pool:
        jobs = {(g,k):pool.submit(worker,mode,g,k,prior,out,src)
                for (g,k),src in roots(cap,place,edge).items()}
        records = {g+"/"+k:j.result() for (g,k),j in jobs.items()}
    files = {f:h for r in records.values() for f,h in r["files"].items()}
    if mode=="replay":
        previous = manifest(out,"live")["files"]
        require(all(files[f]==h for f,h in previous.items()),"selection drift")
        files["live.json"] = digest(out/"live.json")
    save(target,dict(mode=mode,files=files,records=records,seconds=perf_counter()-start))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
