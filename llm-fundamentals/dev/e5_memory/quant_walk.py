"""F658. Cross F639 link construction and F652 Deferred lookup on frozen keys.

First letter is the build bank, second the scoring bank. Keep all raw cues
unchanged. No targets, exhaustive scores or previous winners enter the walks.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from . import cap_cost
from .audit import load, require, save
from .cap_index import FIELDS, Index, budget
from .cap_replay import match, rescore
from .cap_run import append, fields, snapshot
from .deferred import top4
from .deferred_verify import verify as verify_walk
from .edge_geometry import HEADER, LINKS, U32, VECTOR_BYTES, _adjacency
from .graph_gate import available
from .graph_run import rss
from .growth_gate import FILES, HASHES
from .growth_walk import Calls, N, read
from .model import digest
from .pending_run import manifest
from .walk_keys import frozen, topology_digest


ARMS = ("RR","RQ","QR","QQ")
BANK = {"R":"Raw","Q":"Quant"}
SNAP = f"snapshot_{N}.bin"


def build(out, keys):
    """Append one stream in order. No crossed writer or query at an intermediate size."""
    folder = out/"Quant"
    folder.mkdir()
    stats = np.empty((len(keys),len(FIELDS)),np.int64)
    with closing(Index(out,len(keys))) as tree:
        append(tree,keys,stats)
        save(folder/"snapshots.json",[snapshot(folder,tree)])
    np.save(folder/"inserts.npy",stats)


def ledger(out, folder, keys):
    """Reconstruct the published workload, audit stored keys, links and cache."""
    n = len(keys)
    path = folder/f"snapshot_{n}.bin"
    meta = load(folder/"snapshots.json")[-1]
    require(meta["n"]==meta["capacity"]==n and meta["bytes"]==path.stat().st_size
            and meta["sha256"]==digest(path),"construction snapshot")
    inserts = np.load(folder/"inserts.npy",allow_pickle=False)
    require(inserts.dtype==np.int64 and inserts.shape==(n,len(FIELDS)) and
            FIELDS==cap_cost.FIELDS,"insertion ledger")
    sizes = np.arange(1,n+1)
    levels = np.minimum(np.fromiter(cap_cost.draws(n),dtype=np.int64),cap_cost.caps(sizes)[1])
    cap_cost.verify(inserts,sizes,levels,np.r_[0,np.maximum.accumulate(levels)[:-1]],True)
    counts = cap_cost.summary(inserts)["totals"]
    edges = counts["edge_writes"]-counts["evicted"]
    expected = 32+3076*n+4*(n+counts["level"])+8*edges
    with closing(Index(out,n,path=path)) as graph:
        audit = graph.audit(keys)
        stats = graph.stats
    require(all(meta[k]==v for k,v in stats.items() if k!="setup_ns") and
            stats["level"]==levels.max() and stats["entry"]==np.argmax(levels) and
            stats["chain_edges"]==counts["chain_edges"]==2*(n-1) and
            stats["edges"]==audit["checked"]==audit["edges"]==edges and
            stats["size_bytes"]==expected and stats["seed"]==624 and
            audit["reachable"]==audit["n"]==n,"construction counters or native audit")
    return dict(n=n,reads=counts["reads"],ns=counts["ns"],bytes=expected,totals=counts,
                sha256=meta["sha256"],inserts_sha256=digest(folder/"inserts.npy"),
                topology_digest=topology_digest(path,n),keys_sha256=sha256(keys).hexdigest(),
                audit=audit,stats=stats)


def endpoint(folder,ref):
    """F652 Cheap/original. Reproduce all requests, including unsupported misses."""
    rows,prior = (load(f/"records.json") for f in (folder,ref))
    require(len(rows)==len(prior)==available(N),"F652 endpoint coverage")
    for i,(row,old) in enumerate(zip(rows,prior,strict=True)):
        require(row["i"]==old["i"]==i and row["semantic"]==old["semantic"] and
                row["Deferred"]["extra"]==old["Deferred"]["extra"],(i,"F652 decisions"))
        work = row["Deferred"]["answer"].copy()
        actual = work.pop("ranking"),work.pop("distances"),work
        match(old["Deferred"]["answer"],actual,N,i,"Deferred")
    current,original = (read(f,"Deferred") for f in (folder,ref))
    require(current.keys()==original.keys() and all(current[k].dtype==v.dtype and
            current[k].shape==v.shape and current[k].tobytes()==v.tobytes()
            for k,v in original.items()),"F652 endpoint changed")
    calls = len(current["ids"])
    require(calls==available(N)*budget(N)==943340,"RR charge")
    return calls


def capture(out,folder,path,build_keys,score_keys,cues):
    n = len(build_keys)
    saved = Calls(n)
    rows = []
    with frozen(out,path,build_keys,score_keys) as (search,info):
        for i,q in enumerate(cues):
            answer,trace,events,extra = search(q)
            require(answer[2]["budget"]==budget(n) and answer[2]["cache_reads"]==0 and
                    top4(trace)==answer[:2],(i,"Deferred request"))
            saved.append(trace,events)
            rows.append(dict(i=i,Deferred=dict(answer=fields(answer),extra=extra),
                             semantic=top4(trace,extra["semantic_prefix_reads"])[0]))
    save(folder/"records.json",rows)
    saved.save(folder/"Deferred.npz")
    return dict(**info,queries=len(rows))


def upper_lists(path,n):
    """Keep only the short higher-level lists for independent path verification."""
    entries = {}
    with path.open("rb",buffering=1<<20) as f:
        magic,ver,size,seed,layers,entry,_ = HEADER.unpack(f.read(HEADER.size))
        require((magic,ver,size,seed)==(b"CAPG",1,n,624) and 1<=layers<=5,"graph header")
        for i in range(n):
            top, = U32.unpack_from(f.read(VECTOR_BYTES+4),VECTOR_BYTES)
            degree, = U32.unpack(f.read(4))
            require(top<layers and degree<=30,"invalid node")
            f.read(8*degree)
            for level in range(1,top+1):
                degree, = U32.unpack(f.read(4))
                require(degree<=16,"upper degree")
                entries[level,i] = LINKS[degree].unpack(f.read(8*degree))[::2]
        require(f.tell()==path.stat().st_size,"truncated or trailing CAPG data")
    return entry,entries


def check_upper(record,calls,entry,links,n):
    """An upper list is consumed in order. A blocked edge is charged, never scored."""
    work,extra = record["answer"],record["extra"]
    cursor = expansions = edges = stops = 0

    def take(level,node):
        nonlocal cursor
        require(calls[cursor][:3]==(level,-1,node),("upper call",cursor,level,node))
        cursor += 1
        return calls[cursor-1][3]

    for level in range(work["level"],0,-1):
        stop = min(cursor+64,work["budget"]-min(n,4))
        if stop<=cursor:
            stops += 1
            continue
        best = take(level,entry)
        while True:
            parent = entry
            expansions += 1
            for j in links[level,parent]:
                edges += 1
                if cursor==stop:
                    stops += 1
                    break
                value = take(level,j)
                if value<best:
                    best,entry = value,j
            else:
                if entry!=parent:
                    continue
            break
    require(cursor==work["upper"] and calls[cursor][:3]==(0,-1,entry) and
            work["upper_stops"]==stops and expansions+extra["base_expansions"]==work["expansions"]
            and edges+extra["semantic_attempts"]+extra["chain_attempts"]==work["edge_reads"],
            "greedy descent or upper billing")


def replay(folder,path,keys,cues):
    """Recreate every queue decision against original links and the cell's key bank."""
    n = len(keys)
    rows = load(folder/"records.json")
    require([r["i"] for r in rows]==list(range(len(cues))),"request coverage")
    trace = read(folder,"Deferred")
    records = [r["Deferred"] for r in rows]
    graph = _adjacency(path)
    require(len(graph)==n,"snapshot size")
    bill = verify_walk(trace,records,graph,policy="Deferred")
    entry,links = upper_lists(path,n)
    distinct,maximum = 0,0.
    for i,row in enumerate(rows):
        span = slice(*trace["offsets"][i:i+2])
        calls = [(l,-1,j,d) for l,j,d in zip(trace["levels"][span].tolist(),
                 trace["ids"][span].tolist(),trace["distances"][span].tolist(),strict=True)]
        check_upper(records[i],calls,entry,links,n)
        work = records[i]["answer"]
        require(work["budget"]==budget(n) and
                top4(calls,records[i]["extra"]["semantic_prefix_reads"])[0]==row["semantic"],
                "budget or semantic prefix")
        err,count = rescore(keys,cues[i],[(work["ranking"],work["distances"],work)],[calls])
        maximum = max(maximum,err)
        distinct += count
    return {"Deferred":dict(**bill,max_error=maximum,distinct=distinct,
                 unpacked_bytes=sum(v.nbytes for v in trace.values()),
                 packed_bytes=(folder/"Deferred.npz").stat().st_size)}


def inputs(prior,out):
    def array(path,n):
        v = np.load(path,mmap_mode="r",allow_pickle=False)
        require(v.shape==(n,768) and v.dtype==np.float32 and v.flags.c_contiguous,"array layout")
        return v
    banks = dict(R=array(prior/"stream.npy",N),Q=array(out/"keys.npy",N))
    return banks,array(prior/"cues.npy",available(N))


def worker(mode,arm,prior,cap,deferred,out,info):
    start = perf_counter()
    folder = out/arm
    path = (cap if arm[0]=="R" else out/"Quant")/SNAP
    banks,cues = inputs(prior,out)
    require(info["sha256"]==digest(path),"source snapshot changed")
    if mode=="live":
        folder.mkdir()
        result = capture(out,folder,path,banks[arm[0]],banks[arm[1]],cues)
        require(result["topology_digest"]==info["topology_digest"] and
                result["source_sha256"]==info["sha256"] and
                result["build_keys_sha256"]==info["keys_sha256"] and
                result["refresh_scores"]==(info["stats"]["edges"] if arm[0]!=arm[1] else 0),
                (arm,"topology or refreshed cache"))
        if arm=="RR":
            result["endpoint"] = endpoint(folder,deferred/"Cheap/original")
    else:
        result = replay(folder,path,banks[arm[1]],cues)
    require(info["sha256"]==digest(path),"mutated graph")
    files = {f"{arm}/{f}":digest(folder/f) for f in ("records.json","Deferred.npz")}
    elapsed = perf_counter()-start
    print(mode,arm,round(elapsed,2),"s",flush=True)
    return dict(result=result,seconds=elapsed,files=files,snapshot=info["sha256"],peak_rss=rss())


def run(mode,prior,cap,deferred,out,spec):
    from .quant_gate import verify

    gate = verify(prior,cap,deferred,out,spec)
    start = perf_counter()
    target = out/(mode+".json")
    require(mode in ("live","replay") and not target.exists(),"fresh execution")
    require(all(digest(prior/f)==h for f,h in zip(FILES[:2],HASHES[:2],strict=True))
            and digest(out/"keys.npy")==gate["files"]["keys.npy"],"changed banks or queries")
    banks,_ = inputs(prior,out)
    if mode=="live":
        build(out,banks["Q"])
    else:
        live = manifest(out,"live")
    builds = {BANK[k]:ledger(out,root,banks[k]) for k,root in (("R",cap),("Q",out/"Quant"))}
    require(builds["Raw"]["sha256"]=="be30d28b2c7aee41febbe76ada07d8a72909d8d96f8bbee3d8cc762c078e3eb3"
            and builds["Raw"]["reads"]==87094009 and builds["Quant"]["keys_sha256"]!=
            builds["Raw"]["keys_sha256"],"raw original or key identity")
    setup_seconds = perf_counter()-start
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn")) as pool:
        jobs = {a:pool.submit(worker,mode,a,prior,cap,deferred,out,builds[BANK[a[0]]])
                for a in ARMS}
        records = {a:job.result() for a,job in jobs.items()}
    files = {f:h for r in records.values() for f,h in r["files"].items()}
    files.update({"Quant/"+f:digest(out/"Quant"/f) for f in ("inserts.npy","snapshots.json",SNAP)})
    files["keys.npy"] = digest(out/"keys.npy")
    require(files["keys.npy"]==gate["files"]["keys.npy"],"changed keys")
    if mode=="replay":
        require(files==live["files"] and all(
                all(v==live["build"][k][f] for f,v in info.items() if f not in ("audit","stats"))
                for k,info in builds.items()),"changed ledger or results")
        files["live.json"] = digest(out/"live.json")
        for a in ARMS:
            bill = records[a]["result"]["Deferred"]
            require(bill["queries"]==available(N) and bill["reads"]==sum(
                    r["Deferred"]["answer"]["reads"] for r in load(out/a/"records.json")),
                    (a,"query costs"))
        require(records["RR"]["result"]["Deferred"]["reads"]==
                live["records"]["RR"]["result"]["endpoint"]==endpoint(out/"RR",deferred/"Cheap/original"),
                "original Deferred endpoint")
    else:
        require(all(records[a]["result"]["score_keys_sha256"]==builds[BANK[a[1]]]["keys_sha256"]
                    for a in ARMS),"scoring bank")
    save(target,dict(mode=mode,files=files,build=builds,records=records,
                     setup_seconds=setup_seconds,seconds=perf_counter()-start,peak_rss=rss()))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
