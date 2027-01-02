"""F661. Admit order changes only after replaying the frozen controls."""
from contextlib import closing
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

import numpy as np

from . import cap_cost
from .audit import load,require
from .campaign import Setup,verify as admitted
from .cap_index import Index,budget
from .cap_replay import match
from .deferred import query,top4
from .dual_placement import N,QUERIES,orders
from .edge_gate import PIN as PLACE,baseline
from .graph_gate import GROUPS,examples,inputs,reference
from .growth_walk import baseline as beam,read
from .model import digest
from .packed_walk import expand
from .place_gate import damaged
from .quant_audit import keys as checked_keys
from .quant_gate import PIN as RAW,early
from .quant_walk import SNAP,endpoint
from .walk_gate import PINS as PRIOR,checked


PINS = dict(cap=PRIOR["Cheap"],place=PLACE,deferred=PRIOR["F652"],
            quant="2905c1e6386a2e1ccbdd3a8fdbbbdc8e72a2ea2abae67e616900e957cc1a034d")
KERNEL = ("cap.so","cap_build.json")
BOUND = [545,514,519,517]
RR = [558,529,539,536]
Q = QUERIES


def intact(root,files,names=None):
    for f in files if names is None else names:
        require(digest(root/f)==files[f],("changed input",root,f))


def sources(cap,place,deferred,quant):
    """The four raw images originate in two experiments. Follow both hash chains."""
    cap_files = checked(cap/"audit.json",PINS["cap"])["files"]
    place_files = checked(place/"audit.json",PINS["place"])["files"]
    intact(place,place_files)
    trials = load(place/"replay.json")["files"]
    raw = checked(deferred/"audit.json",PINS["deferred"])
    require(raw["Cheap"]["passed"],"F652 Cheap not established")
    intact(deferred,raw["files"],("summary.json","qualification.json"))
    old = checked(quant/"audit.json",PINS["quant"])
    require(old["passed"] and all(old["decision"].values()),"F658 did not pass")
    require(old["diagnostic"]["QFlat"]==dict(reads=N*Q,top4_ties=0,cutoff_ties=0),
            "QFlat tie or exact charge")
    intact(quant,old["files"])
    require(load(quant/"cap_build.json")["sha256"]==old["files"]["cap.so"],"kernel")
    snapshots = {}
    for name,order in orders().items():
        folder = baseline(cap,place,name)
        if name=="original":
            files = cap_files
            require(np.array_equal(order,np.arange(N)),"original order")
        else:
            files = checked(folder/"replay.json",trials[name+"/replay.json"])["files"]
            intact(folder,files,["placement.npy"])
            saved = np.load(folder/"placement.npy",allow_pickle=False)
            require(saved.dtype==np.int64 and np.array_equal(order,saved),"F640 placement")
        intact(folder,files,("snapshots.json","inserts.npy","results.jsonl"))
        meta = load(folder/"snapshots.json")[-1]
        stamp = meta["sha256"]
        require(meta["n"]==N and digest(folder/SNAP)==stamp and
                stamp==(RAW if name=="original" else files[SNAP]),(name,"raw image"))
        snapshots[name] = stamp
        intact(deferred,raw["files"],[f"Cheap/{name}/{f}" for f in ("records.json","Deferred.npz")])
    return dict(pins=PINS,quant=old["files"],snapshots=snapshots)


def replay(tree,cues,folder,bound=None):
    """Check the complete score stream and event log using the deployed library."""
    rows = load(folder/"records.json")
    trace = read(folder,"Deferred")
    require(len(rows)==len(cues)==Q and trace["offsets"].shape==(Q+1,) and
            trace["offsets"][0]==0 and trace["offsets"][-1]==len(trace["ids"]),"replay size")
    for i,(q,row) in enumerate(zip(cues,rows,strict=True)):
        if bound is not None:
            match(bound[i],tree.query(q),N,i,"Bound")
        ans,calls,events,extra = query(tree,q,"Deferred")
        item = row["Deferred"]
        match(item["answer"],ans,N,i,"Deferred")
        span = slice(*trace["offsets"][i:i+2])
        levels,left,ids,dist = zip(*calls,strict=True)
        require(i==row["i"] and set(left)=={-1} and extra==item["extra"] and
                row["semantic"]==top4(calls,extra["semantic_prefix_reads"])[0] and
                np.array_equal(levels,trace["levels"][span]) and
                np.array_equal(ids,trace["ids"][span]) and
                np.asarray(dist,np.float32).tobytes()==trace["distances"][span].tobytes() and
                np.array_equal(events,trace["events"][span]),(folder,i,"Deferred trace"))
    return [r["Deferred"]["answer"]["ranking"] for r in rows],len(trace["ids"])


def controls(out,cap,place,deferred,cues,panel,refs,truth,gate):
    damaged_ids = {}
    retained = {"Bound":[],"RR":[]}
    total = 0
    sizes = np.arange(1,N+1)
    levels = np.minimum(np.fromiter(cap_cost.draws(N),np.int64),cap_cost.caps(sizes)[1])
    before = np.r_[0,np.maximum.accumulate(levels)[:-1]]
    work = load(deferred/"summary.json")["Cheap"]["placements"]
    for k,order in orders().items():
        if k!="original":
            damaged_ids[k] = damaged(panel,refs,truth,order)
            gate.passed("placement",k,len(truth))
        root = baseline(cap,place,k)
        log = np.load(root/"inserts.npy",allow_pickle=False)
        require(log.shape==(N,len(cap_cost.FIELDS)) and log.dtype==np.int64 and
                log[:,0].sum()==work[k]["cost"]["build"],(k,"insertion ledger"))
        cap_cost.verify(log,sizes,levels,before,True)
        saved = beam(root,N)
        with closing(Index(out,N,path=root/SNAP)) as tree:
            raw,calls = replay(tree,cues,deferred/"Cheap"/k,saved)
        require(calls==Q*budget(N),(k,"raw query work"))
        total += calls
        for arm,ids in (("Bound",[b["ranking"] for b in saved]),("RR",raw)):
            retained[arm].append({i for i in truth if panel[i]["support"][0] in order[ids[i]]})
        gate.passed("orders",k,len(raw))
    require(damaged_ids==load(place/"qualification.json")["damaged"],"wrong-ID control")
    shared = {}
    for arm,want,count in (("Bound",BOUND,458),("RR",RR,493)):
        sets = retained[arm]
        shared[arm] = sorted(set.intersection(*sets))
        require(list(map(len,sets))==want and len(shared[arm])==count,(arm,"placement control"))
        gate.passed("common",arm,count)
    require(total==3773360,"F652 ledger")
    gate.passed("common","calls",total)
    return dict(damaged=damaged_ids,shared=shared,raw_calls=total)


def compact(out,quant,cues,panel,truth,gate):
    packed = load(quant/"packed.json")
    old = load(quant/"audit.json")
    storage = old["storage"]
    image = quant/"Quant/compact.bin"
    require(image.stat().st_size==packed["packed_bytes"]==storage["packed_bytes"] and
            storage["packed_bytes"]==71821912 and 4*storage["packed_bytes"]<=storage["raw_bytes"] and
            old["cost"]["QQ"]["total"]==89126917<Q*N,"F658 work or storage")
    with TemporaryDirectory(dir=out) as root:
        restored = Path(root)/SNAP
        n,edges = expand(image,restored)
        require(n==N and edges==packed["edges"] and
                digest(restored)==packed["restored_sha256"]==old["files"]["Quant/"+SNAP],
                "F658 packed restore")
        gate.passed("packed","rows",n)
        with closing(Index(out,N,path=restored)) as tree:
            ranks,calls = replay(tree,cues,quant/"QQ")
    kept = [i for i in truth if panel[i]["support"][0] in ranks[i]]
    require(kept==old["ids"]["QQ"]["retained"] and len(kept)==545 and
            calls==old["cost"]["QQ"]["reads"],"F658 original QQ")
    gate.passed("packed","QQ",len(ranks))
    return dict(kept=len(kept),reads=calls,total=old["cost"]["QQ"]["total"],
                bytes=storage["packed_bytes"])


def run(prior,cap,place,deferred,quant,out,spec):
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"fresh qualification required")
    gate = Setup(out,spec)
    source = sources(cap,place,deferred,quant)
    for f in KERNEL:
        copyfile(quant/f,out/f)
    intact(out,source["quant"],KERNEL)
    x,cues,panel = inputs(prior)
    refs = reference(prior)
    exact = load(quant/"exact.json")
    first = examples(panel)
    for g,n in {**GROUPS,"first":len(first)}.items():
        gate.passed("coverage",g,n)
    require(exact["Flat"]["ranking"]==[refs[N,i]["Flat"]["ranking"] for i in range(Q)] and
            all(len(exact[a]["ranking"])==Q and exact[a]["reads"]==N*Q for a in ("Flat","QFlat")),
            "canonical exact ranks")
    truth = [i for i,p in enumerate(panel) if p["group"]=="old" and
             p["support"][0] in exact["Flat"]["ranking"][i]]
    require(len(truth)==580 and endpoint(quant/"RR",deferred/"Cheap/original")==943340,
            "F658 raw control or exact-hit eligibility")
    keys,payload = checked_keys(quant,x,load(quant/"codec.json"))
    for k,n in dict(rows=len(x),payload=payload.nbytes,old=len(truth),exact=len(cues)).items():
        gate.passed("source",k,n)
    initial = early(out,x,keys,cues,panel,refs)
    require(initial==load(quant/"qualification.json")["initial"],"F658 prefix changed")
    for a,v in initial.items():
        require(min(v["flat"],v["graph"])>=.8*len(first) and
                max(v["flat_displaced"],v["graph_displaced"])<=.05*len(first),(a,"prefix signal"))
        gate.passed("prefix",a,len(first))
    raw = controls(out,cap,place,deferred,cues,panel,refs,truth,gate)
    original = compact(out,quant,cues,panel,truth,gate)
    gate.finish(KERNEL,**source,**raw,original=original,initial=initial)


def verify(prior,cap,place,deferred,quant,out,spec):
    proof = admitted(out,spec)
    source = sources(cap,place,deferred,quant)
    require(all(proof[k]==v for k,v in source.items()) and
            proof["files"]=={k:source["quant"][k] for k in KERNEL},"admitted sources changed")
    inputs(prior)
    reference(prior)
    return proof


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
