"""F640. Independent endpoint builds in three alternative arrival orders."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter, perf_counter_ns, process_time

import numpy as np

from . import cap_replay, cap_run, graph_run
from .audit import load, log, require, save
from .cap_cost import check_cost
from .cap_index import FIELDS, Index
from .dual_placement import orders
from .graph_index import Index as Stock
from .graph_run import rss, write
from .growth_gate import inputs
from .model import digest
from .place_gate import verify

ORDERS = ("last","shuffle","half")


def stock_graph(stock, folder, x, cues):
    """Keep a direct F631 execution as a check on the stock trace callback."""
    n = len(x)
    folder.mkdir()
    before = rss()
    stats = np.empty((n,2),dtype=np.int64)
    setup = perf_counter_ns()
    with closing(Stock(stock,n)) as tree:
        setup = perf_counter_ns()-setup
        for i,row in enumerate(x):
            stats[i] = tree.add(i,row)
            if (i+1)%16384==0:
                print(folder.parent.name,"stock writes",i+1,flush=True)
        require(stats[0,0]==0 and (stats[1:,0]>0).all() and (stats[:,1]>0).all(), "stock writes")
        np.save(folder/"inserts.npy",stats)
        with (folder/"results.jsonl").open("x") as stream:
            for i,q in enumerate(cues):
                write(stream,n=n,i=i,H32=graph_run.fields(tree.search(q,32)))
        path = folder/f"snapshot_{n}.bin"
        start = perf_counter_ns()
        tree.save(path)
        elapsed = perf_counter_ns()-start
        meta = dict(n=n,level=tree.level,bytes=tree.size_bytes,setup_ns=setup,save_ns=elapsed,
                    peak_rss=rss(),initial_rss=before,sha256=digest(path))
        save(folder/"snapshots.json",[meta])
    return meta,int(stats[:,0].sum())


def live(out, stock, folder, x, cues, order):
    folder.mkdir()
    np.save(folder/"placement.npy",order)
    n = len(x)
    raw, stock_reads = stock_graph(stock,folder/"stock",x,cues)
    source = folder/"stock"/f"snapshot_{n}.bin"
    stats = np.empty((n,len(FIELDS)),dtype=np.int64)
    with closing(Index(out,n)) as tree:
        cap_run.append(tree,x,stats)
        require(tree.n==n and digest(source)==raw["sha256"], "graph build")
        np.save(folder/"inserts.npy",stats)
        # Store insertion positions in every ranking. Scoring alone uses
        # placement.npy to recover F624's canonical evidence labels.
        with closing(Index(out,n,path=source,stock=True)) as base, \
                (folder/"results.jsonl").open("x") as stream:
            direct = log(folder/"stock"/"results.jsonl")
            for i,(q,old) in enumerate(zip(cues,direct,strict=True)):
                result = cap_run.search(tree,base,q,i)
                require((old["n"],old["i"])==(n,i) and all(
                    result["H32"][k]==old["H32"][k] for k in ("ranking","distances","reads")),
                    ("changed stock search",i))
                write(stream,n=n,i=i,**result)
            probe_setup = base.stats["setup_ns"]
        bounded = cap_run.snapshot(folder,tree)
        save(folder/"snapshots.json",[bounded])
    files = {"placement.npy":digest(folder/"placement.npy")}
    for prefix,meta in (("",bounded),("stock/",raw)):
        for key in ("inserts.npy","results.jsonl","snapshots.json"):
            files[prefix+key] = digest(folder/(prefix+key))
        files[prefix+source.name] = meta["sha256"]
    return dict(files=files,stock_writes=stock_reads,bounded_writes=int(stats[:,0].sum()),
                probe_setup_ns=probe_setup)


def replay(out, folder, x, cues, order):
    prior = load(folder/"live.json")
    n = len(x)
    require(prior["order"]==folder.name and prior["n"]==n and prior["queries"]==len(cues)
            and np.array_equal(order,np.load(folder/"placement.npy",allow_pickle=False))
            and prior["placement_sha256"]==sha256(order.tobytes()).hexdigest(), "placement drift")
    files = prior["files"].copy()
    files["live.json"] = digest(folder/"live.json")
    for name,h in files.items():
        if not name.endswith(".bin"):
            require(digest(folder/name)==h, ("changed live data",name))
    rows = list(log(folder/"results.jsonl"))
    require(len(rows)==len(cues) and all((r["n"],r["i"])==(n,i) for i,r in enumerate(rows)),
            "endpoint coverage")
    raw, = load(folder/"stock"/"snapshots.json")
    bounded, = load(folder/"snapshots.json")
    for key,s in (("stock/",raw),("",bounded)):
        require(s["n"]==n and files[key+f"snapshot_{n}.bin"]==s["sha256"], "snapshot table")
    # F639 reloads check hashes, adjacency, source bytes, every cached
    # distance and each recorded candidate, without rebuilding either graph.
    ref = log(folder/"stock"/"results.jsonl")
    a = cap_replay.snapshot(out,folder/"stock",raw,x,cues,rows,ref,True)
    require(next(ref,None) is None,"extra stock responses")
    b = cap_replay.snapshot(out,folder,bounded,x,cues,rows,None,False)
    writes = np.load(folder/"stock"/"inserts.npy",allow_pickle=False)
    require(writes.shape==(n,2) and writes.dtype==np.int64 and writes[0,0]==0
            and (writes[1:,0]>0).all() and (writes[:,1]>0).all()
            and int(writes[:,0].sum())==prior["stock_writes"], "stock charge")
    work = check_cost(np.load(folder/"inserts.npy",allow_pickle=False),rows,n)
    size = work["storage"]
    require(work["insert"]["reads"]==prior["bounded_writes"]
            and size["semantic_edges"]==bounded["edges"]==b["audit"]["checked"]
            and size["snapshot_bytes"]==bounded["bytes"]
            and size["allocated_at_n"]==bounded["allocated_bytes"]
            and size["scratch_at_n"]==bounded["scratch_bytes"], "bounded charge")
    return dict(files=files,checks=4*len(rows),native=a,bounded=b,work=work,
                trace_scores=a["trace_scores"]+b["trace_scores"],edge_scores=b["audit"]["checked"],
                rescored=a["rescored"]+b["rescored"],clipped=a["clipped"],
                max_error=max(a["max_error"],b["max_error"]))


def worker(mode, prior, stock, out, name):
    start, cpu = perf_counter(), process_time()
    x,cues,_ = inputs(prior)
    order = orders()[name]
    placed = np.ascontiguousarray(x[order])
    del x
    folder = out/name
    if mode=="live":
        data = live(out,stock,folder,placed,cues,order)
    else:
        data = replay(out,folder,placed,cues,order)
    data.update(order=name,n=len(placed),queries=len(cues),pid=os.getpid(),peak_rss=rss(),
                placement_sha256=sha256(order.tobytes()).hexdigest(),
                seconds=perf_counter()-start,cpu_seconds=process_time()-cpu)
    path = folder/f"{mode}.json"
    save(path,data)
    print(name,mode,"seconds",data["seconds"],"peak bytes",data["peak_rss"],flush=True)
    return digest(path)


def run(mode, prior, stock, cap, dual, out, spec, archive):
    require(mode in ("live","replay"), "mode")
    verify(prior,stock,cap,dual,out,spec,archive)
    require(not (out/f"{mode}.json").exists(), "fresh mode required")
    records = {}
    if mode=="live":
        require(not any((out/name).exists() for name in ORDERS), "fresh order directories")
    else:
        earlier = load(out/"live.json")["files"]
        for name in ORDERS:
            key = name+"/live.json"
            require(not (out/name/"replay.json").exists() and digest(out/key)==earlier[key],
                    ("prior order report",name))
        records["live.json"] = digest(out/"live.json")
    # Spawn cold workers with independent serial native libraries and BLAS.
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context("spawn"),
                             max_tasks_per_child=1) as pool:
        jobs = {k:pool.submit(worker,mode,prior,stock,out,k) for k in ORDERS}
        for k,job in jobs.items():
            records[f"{k}/{mode}.json"] = job.result()
    info = dict(mode=mode,orders=list(ORDERS),processes=3,threads=1,
                seconds=perf_counter()-start,files=records)
    save(out/f"{mode}.json",info)
    print(mode,"parallel seconds",info["seconds"],flush=True)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
