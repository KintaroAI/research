"""F642. One changed replacement policy, four independently replayable builds."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .audit import require,save,load
from .cap_cost import check_cost
from .cap_index import FIELDS,Index
from .cap_replay import snapshot as recover
from .cap_run import append,fields,snapshot
from .dual_placement import orders,N
from .edge_build import stats
from .edge_gate import verify,baseline
from .graph_gate import inputs
from .graph_run import write
from .model import digest
from .place_score import endpoint


def collect(folder):
    return {f:digest(folder/f) for f in ("snapshots.json","inserts.npy","placement.npy",
                                        f"snapshot_{N}.bin","results.jsonl")}


def worker(mode,name,prior,cap,place,out):
    start = perf_counter()
    order = orders()[name]
    folder = out/name
    x,cues,_ = inputs(prior)
    x = x[order]
    source = baseline(cap,place,name)
    old = endpoint(source)
    if mode=="live":
        folder.mkdir()
        np.save(folder/"placement.npy",order)
        writes = np.empty((N,len(FIELDS)),dtype=np.int64)
        with closing(Index(out,N)) as tree:
            append(tree,x,writes)
            np.save(folder/"inserts.npy",writes)
            extra = stats(tree)
            with (folder/"results.jsonl").open("x") as stream:
                for q,row in zip(cues,old,strict=True):
                    # Keep the F639 on-disk schema. This run's Bound arm is Path.
                    row["Bound"] = fields(tree.query(q))
                    write(stream,**row)
            require(stats(tree)==extra,"search changed telemetry")
            save(folder/"snapshots.json",[snapshot(folder,tree)])
        record = dict(files=collect(folder),extra=extra)
    else:
        files = collect(folder)
        live = load(folder/"live.json")
        require(files==live["files"] and np.array_equal(order,np.load(folder/"placement.npy")),
                "changed build")
        files["live.json"] = digest(folder/"live.json")
        rows = endpoint(folder)
        for r,b in zip(rows,old,strict=True):
            require(all(r[k]==b[k] for k in ("H32","Same","Cut")),"controls")
        work = check_cost(np.load(folder/"inserts.npy"),rows,N)
        meta, = load(folder/"snapshots.json")
        report = recover(out,folder,meta,x,cues,rows,None,False)
        require(report["audit"]["checked"]==work["storage"]["semantic_edges"] and
                report["trace_scores"]==work["query"]["reads"],"snapshot accounting")
        record = dict(files=files,bounded=report,work=work)
    record.update(order=name,n=N,queries=len(cues),seconds=perf_counter()-start)
    save(folder/(mode+".json"),record)
    print(mode,name,record["seconds"],flush=True)
    return digest(folder/(mode+".json"))


def run(mode,prior,stock,cap,dual,place,out,spec,archive):
    verify(prior,stock,cap,dual,place,out,spec,archive)
    target = out/(mode+".json")
    require(mode in ("live","replay") and not target.exists(),"new run expected")
    if mode=="replay":
        for k,h in load(out/"live.json")["files"].items():
            require(digest(out/k)==h,"changed live manifest")
    start = perf_counter()
    names = list(orders())
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn"),
                             max_tasks_per_child=1) as pool:
        work = {n:pool.submit(worker,mode,n,prior,cap,place,out) for n in names}
        files = {n+"/"+mode+".json":t.result() for n,t in work.items()}
    save(target,dict(mode=mode,seconds=perf_counter()-start,files=files))


if __name__=="__main__":
    run(sys.argv[1], *map(Path,sys.argv[2:]))
