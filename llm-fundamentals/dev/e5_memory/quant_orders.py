"""F661. Rebuild F658 QQ on three prescribed placement orders.

The writer consumes decoded payloads only. The canonical decoded table is
a read-only cross-check. Local graph IDs stay local throughout this module.
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
import os
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter

import numpy as np

from . import packed_walk, quant_walk as walk
from .audit import load, require, save
from .codes import decode
from .dual_placement import N, QUERIES, orders
from .graph_audit import PINNED
from .graph_run import rss
from .model import digest
from .pending_run import manifest


NEW = ("last","shuffle","half")
LIB = ("cap.so","cap_build.json")
GRAPH = "Quant/"+walk.SNAP
TRACES = ("QQ/records.json","QQ/Deferred.npz")
LOCAL = (*LIB,"placement.npy","nibble.npz","Quant/inserts.npy","Quant/snapshots.json",GRAPH,*TRACES)


def matrix(path,n):
    data = np.load(path,mmap_mode="r",allow_pickle=False)
    require(data.shape==(n,768) and data.dtype==np.float32 and data.flags.c_contiguous,
            (path,"invalid array layout"))
    return data


def reordered(folder,quant,order,write):
    """Decode from the local archive, independently checking the assignment of every row."""
    require(order.dtype==np.int64 and np.array_equal(np.sort(order),np.arange(N)),
            "invalid placement")
    if write:
        np.save(folder/"placement.npy",order)
    placement = np.load(folder/"placement.npy",allow_pickle=False)
    require(placement.dtype==np.int64 and np.array_equal(order,placement),"wrong order")
    with np.load(quant/"nibble.npz",allow_pickle=False) as z:
        expected = {k:z[k][order] for k in ("values","scale")}
    if write:
        np.savez(folder/"nibble.npz",**expected)
    with np.load(folder/"nibble.npz",allow_pickle=False) as z:
        data = dict(z)
    require(data.keys()==expected.keys() and data["scale"].shape==(N,) and
            data["values"].shape==(N,384) and all(a.dtype==expected[k].dtype and
            np.array_equal(a,expected[k]) for k,a in data.items()),"payload remapping")
    del expected
    reference = matrix(quant/"keys.npy",N)
    keys = np.empty((N,768),np.float32)
    for i in range(0,N,4096):
        block = slice(i,i+4096)
        keys[block] = decode({k:v[block] for k,v in data.items()},"Nibble",{})
        require(keys[block].tobytes()==reference[order[block]].tobytes(),
                (i,"decoded row mismatch"))
    return keys


def worker(mode,name,prior,quant,out):
    start = perf_counter()
    folder = out/name
    live = mode=="live"
    order = orders()[name]
    stamp = sha256(order.tobytes()).hexdigest()
    if live:
        folder.mkdir()
        for f in LIB:
            copyfile(out/f,folder/f)
    else:
        earlier = manifest(folder,"live")
        require(earlier["order"]==name and earlier["placement_sha256"]==stamp,"placement drift")
    require(all(digest(out/f)==digest(folder/f) for f in LIB),"native library drift")
    keys = reordered(folder,quant,order,live)
    cues = matrix(prior/"cues.npy",QUERIES)
    if live:
        walk.build(folder,keys)
    build = walk.ledger(folder,folder/"Quant",keys)
    path = folder/GRAPH
    then = perf_counter()
    if live:
        (folder/"QQ").mkdir()
        result = walk.capture(folder,folder/"QQ",path,keys,keys,cues)
        require(result["queries"]==QUERIES and result["topology_digest"]==build["topology_digest"]
                and result["source_sha256"]==result["expanded_sha256"]==build["sha256"]
                and result["score_keys_sha256"]==result["build_keys_sha256"]==build["keys_sha256"]
                and result["refresh_scores"]==result["temporary_bytes"]==0,(name,"QQ binding"))
    else:
        require(all(v==earlier["build"]["Quant"][k] for k,v in build.items()
                    if k not in ("stats","audit")),(name,"changed construction"))
        result = walk.replay(folder/"QQ",path,keys,cues)
        bill = result["Deferred"]
        require(bill["queries"]==QUERIES and bill["reads"]==sum(
                r["Deferred"]["answer"]["reads"] for r in load(folder/"QQ/records.json")),
                (name,"query bill"))
    seconds = perf_counter()-then
    files = {f:digest(folder/f) for f in LOCAL}
    require(files[GRAPH]==build["sha256"],(name,"changed graph"))
    if not live:
        require(earlier["files"]==files,(name,"changed evidence"))
        files["live.json"] = digest(folder/"live.json")
    row = dict(result=result,seconds=seconds,peak_rss=rss(),snapshot=files[GRAPH],
               files={f:files[f] for f in TRACES})
    save(folder/(mode+".json"),dict(mode=mode,order=name,n=N,queries=QUERIES,
         placement_sha256=stamp,files=files,setup_seconds=then-start,
         seconds=perf_counter()-start,peak_rss=rss(),build={"Quant":build},records={"QQ":row}))
    files[mode+".json"] = digest(folder/(mode+".json"))
    if not live:
        del keys
        packed_walk.run(folder)
        packed = manifest(folder,"packed")
        require(packed["n"]==N and packed["expanded_bytes"]==build["bytes"] and
                packed["restored_sha256"]==files[GRAPH] and
                packed["topology_digest"]==build["topology_digest"],(name,"NIB4 restore"))
        files["packed.json"] = digest(folder/"packed.json")
        files["Quant/compact.bin"] = packed["compact_sha256"]
    total = perf_counter()-start
    print(mode,name,round(total,2),"s",flush=True)
    return {name+"/"+k:v for k,v in files.items()},dict(seconds=total,peak_rss=rss())


def run(mode,prior,cap,place,deferred,quant,out,spec):
    from .quant_order_gate import verify

    for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    proof = verify(prior,cap,place,deferred,quant,out,spec)
    start = perf_counter()
    target = out/(mode+".json")
    require(mode in ("live","replay") and not target.exists(),"fresh execution")
    files = {f:digest(out/f) for f in (*LIB,"qualification.json")}
    require(all(files[f]==proof["files"][f]==proof["quant"][f] for f in LIB)
            and all(digest(quant/f)==proof["quant"][f] for f in ("keys.npy","nibble.npz"))
            and digest(prior/"cues.npy")==PINNED["cues.npy"],"changed library, bank or queries")
    if mode=="live":
        require(all(not (out/name).exists() for name in NEW),"existing output")
    else:
        earlier = manifest(out,"live")
        require(all(not (out/name/f).exists() for name in NEW for f in
                    ("replay.json","packed.json","Quant/compact.bin")),"existing replay")
    records = {}
    with ProcessPoolExecutor(max_workers=len(NEW),mp_context=get_context("spawn")) as pool:
        jobs = {name:pool.submit(worker,mode,name,prior,quant,out) for name in NEW}
        for name,job in jobs.items():
            local,records[name] = job.result()
            files.update(local)
    if mode=="replay":
        require(earlier["files"].items()<=files.items(),"changed live evidence")
        files["live.json"] = digest(out/"live.json")
    require(all(digest(out/f)==h for f,h in files.items()),"evidence drift")
    save(target,dict(mode=mode,orders=NEW,files=files,seconds=perf_counter()-start,
                     queries=QUERIES*len(NEW),records=records))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
