"""F655. Check the old beam at every size and both prior policies at the endpoint."""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np

from .audit import load, require
from .campaign import Setup, verify as admitted
from .cap_gate import probes
from .cap_index import Index
from .cap_replay import match
from .deferred import query
from .deferred_gate import small
from .graph_gate import GROUPS, inputs, reference, examples, available, SIZES
from .growth import exact
from .growth_walk import ARMS, N, baseline, read
from .model import digest

PINS = {"Cheap":"ccc05142894a2cd3e666ad1b161f8e0fe7e3a684cb271a15b4a037385ee270f7",
        "Path":"f9dd06dade54ba66bc3361e48bff773b00a53077461630590146c1eea1043d36",
        "F652":"91c152c08a9bff1b6a45cedb82ac8c3b0942c0217e35b79cc5c66235fbc14c09"}
FLAT = (632,631,628,624,616,606,596,580)
BOUND = (627,626,619,618,609,584,572,545)


def checked(path,h):
    require(digest(path)==h,(path,"source hash"))
    return load(path)


def sources(cap,edge,deferred):
    copies = checked(deferred/"audit.json",PINS["F652"])["files"]
    for g in ("Cheap","Path"):
        for name in ("records.json","Pending.npz","Deferred.npz"):
            f = f"{g}/original/{name}"
            require(digest(deferred/f)==copies[f],(f,"endpoint"))
    qual = checked(deferred/"qualification.json",copies["qualification.json"])
    build = checked(deferred/"cap_build.json",qual["files"]["cap_build.json"])
    require(digest(deferred/"cap.so")==build["sha256"]==qual["files"]["cap.so"],"kernel")
    snaps = {}
    for g,folder in (("Cheap",cap),("Path",edge)):
        files = checked(folder/"audit.json",PINS[g])["files"]
        if g=="Path":
            outer = checked(folder/"live.json",files["live.json"])
            folder = folder/"original"
            files = checked(folder/"live.json",outer["files"]["original/live.json"])["files"]
            require(digest(folder/"placement.npy")==files["placement.npy"] and
                    np.array_equal(np.load(folder/"placement.npy"),np.arange(N)),"Path order")
        for f in ("results.jsonl","inserts.npy","snapshots.json"):
            require(digest(folder/f)==files[f],(g,f))
        meta = load(folder/"snapshots.json")
        require([m["n"] for m in meta]==(list(SIZES) if g=="Cheap" else [N]),"prefix coverage")
        snaps[g] = {}
        for m in meta:
            n = m["n"]
            path = folder/f"snapshot_{n}.bin"
            require(m["bytes"]==path.stat().st_size and m["sha256"]==digest(path) and
                    m["chain_edges"]==2*(n-1),(g,n,"graph"))
            snaps[g][str(n)] = m["sha256"]
    return snaps


def endpoint(tree,cues,folder):
    rows = load(folder/"records.json")
    require(len(rows)==len(cues)==available(N),"eligibility")
    for arm in ARMS:
        trace = read(folder,arm)
        for i,(r,q) in enumerate(zip(rows,cues,strict=True)):
            result,steps,events,counts = query(tree,q,arm)
            match(r[arm]["answer"],result,N,i,arm)
            levels,left,ids,dist = zip(*steps,strict=True)
            span = slice(*trace["offsets"][i:i+2])
            require(r["i"]==i and counts==r[arm]["extra"] and set(left)=={-1} and
                    np.array_equal(events,trace["events"][span]) and
                    np.array_equal(levels,trace["levels"][span]) and
                    np.array_equal(ids,trace["ids"][span]) and
                    np.array_equal(dist,trace["distances"][span]),(arm,i,"F652 replay"))


def check(prior,cap,edge,deferred,out,spec,stock):
    gate = Setup(out,spec)
    snaps = sources(cap,edge,deferred)
    probes(out,stock,gate)
    tests = load(out/"cap_build.json")["deferred"]
    for k in ("queries","policies","chain","cut","duplicate","bridge","tie"):
        gate.passed("policy",k,tests[k])
    x,cues,panel = inputs(prior)
    refs = reference(prior)
    first = examples(panel)
    for i in first.values():
        require(exact(x[:1024],cues[i])["ranking"]==refs[1024,i]["Flat"]["ranking"],"flat")
    gate.passed("cues","Flat",len(first))
    early = small(out,x,cues,panel)
    for a,(hits,displaced) in early.items():
        require(hits>=.8*192 and displaced<=.05*192,("prefix",a))
        gate.passed("cues",a,192)
    for k,v in GROUPS.items():
        gate.passed("coverage",k,v)
    for g,folder in (("Cheap",cap),("Path",edge/"original")):
        done = 0
        for key,h in snaps[g].items():
            n = int(key)
            records = baseline(folder,n)
            path = folder/f"snapshot_{n}.bin"
            with closing(Index(out,n,path=path)) as tree:
                require(tree.n==n,"prefix size")
                for i,row in enumerate(records):
                    match(row,tree.query(cues[i],trace=True),n,i,"Bound")
                done += len(records)
                if n==N:
                    endpoint(tree,cues,deferred/g/"original")
                    gate.passed("endpoint",g,len(ARMS)*len(records))
            require(digest(path)==h,"graph changed")
            j = list(SIZES).index(n)
            old = [i for i,r in enumerate(panel) if r["group"]=="old" and
                   r["support"][0] in refs[n,i]["Flat"]["ranking"]]
            kept = sum(panel[i]["support"][0] in records[i]["ranking"] for i in old)
            require(len(old)==FLAT[j] and (g!="Cheap" or kept==BOUND[j]),(n,"old beam",kept))
        gate.passed("bound",g,done)
    gate.finish(["cap_build.json","cap_probe.json","cap.so"],snapshots=snaps,pins=PINS,
                initial=early,flat=FLAT,bound=BOUND)


def verify(prior,cap,edge,deferred,out,spec):
    gate = admitted(out,spec)
    require(gate["snapshots"]==sources(cap,edge,deferred) and gate["pins"]==PINS,"source drift")
    inputs(prior)
    reference(prior)
    return gate


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
