"""F642. Require the original four endpoint decisions before changing construction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np

from .audit import require,load
from .campaign import Setup, verify as admitted
from .cap_gate import probes
from .cap_replay import snapshot
from .dual_placement import orders,N,QUERIES
from .graph_gate import GROUPS,inputs,reference
from .model import digest
from .place_gate import controls,sources
from .place_score import endpoint

PIN = "c795c9dc6b7e614b3ba3f5b9247b32dd481c145a3d7158f0575c1b666bd3c3f0"


def baseline(cap,place,name):
    return cap if name=="original" else place/name


def previous(stock,cap,dual,place,archive):
    snaps = sources(stock,cap,dual,archive)
    require(digest(place/"audit.json")==PIN,"F640 audit")
    old = load(place/"audit.json")
    for f,h in old["files"].items():
        require(digest(place/f)==h,("changed F640 report",f))
    for f,h in load(place/"replay.json")["files"].items():
        require(digest(place/f)==h,("changed F640 replay",f))
    for name,order in orders().items():
        if name=="original":
            continue
        proof = load(place/name/"replay.json")
        for f in ("results.jsonl","snapshots.json","inserts.npy","placement.npy"):
            require(digest(place/name/f)==proof["files"][f],("changed F640 data",name,f))
        require(np.array_equal(order,np.load(place/name/"placement.npy")),"order mismatch")
    require([old["placements"][k]["old"]["Bound"]["kept"] for k in orders()]==[545,514,519,517]
            and old["common"]["old"]["Bound"]["kept"]==458,"published answers")
    return snaps


def check(prior,stock,cap,dual,place,out,spec,archive):
    gate = Setup(out,spec)
    meta = previous(stock,cap,dual,place,archive)
    probes(out,stock,gate)
    tests = load(out/"cap_build.json")
    require(tests["edge_tests"]>=6 and tests["edge"]["changed"]>0,"alternate victim")
    gate.passed("probe","alternate",tests["edge_tests"])
    x,cues,panel = inputs(prior)
    refs = reference(prior)
    result = controls(out,stock,meta[0],x,cues,panel,refs)
    result["Path"] = result.pop("Bound")
    for arm,(hits,wrong) in result.items():
        require(hits>=.8*192 and wrong<=.05*192,("early retrieval",arm))
        gate.passed("cues",arm,192)
    old = [i for i,p in enumerate(panel) if p["group"]=="old" and
           p["support"][0] in refs[N,i]["Flat"]["ranking"]]
    require(len(old)==580,"original eligibility")
    for group,n in GROUPS.items():
        gate.passed("coverage",group,n)
    mappings = orders()
    for k,v in (("records",len(x)),("cues",len(cues)),("old",len(old)),("orders",len(mappings))):
        gate.passed("workload",k,v)

    def replay(name):
        source = baseline(cap,place,name)
        rows = endpoint(source)
        meta = load(source/"snapshots.json")[-1]
        verified = snapshot(out,source,meta,x[mappings[name]],cues,rows,None,False)
        require(verified["trace_scores"]==sum(r["Bound"]["reads"] for r in rows),"query charge")
        return verified

    with ThreadPoolExecutor(max_workers=4) as pool:
        snapshots = dict(zip(mappings,pool.map(replay,mappings),strict=True))
    for name in mappings:
        gate.passed("replay",name,QUERIES)
    print("early and displaced",result)
    gate.finish(["cap_build.json","cap_probe.json","cap.so"],initial=result,previous=PIN,
                replay=snapshots)


def verify(prior,stock,cap,dual,place,out,spec,archive):
    proof = admitted(out,spec)
    require(proof["previous"]==PIN,"bad baseline")
    previous(stock,cap,dual,place,archive)
    inputs(prior)
    reference(prior)


if __name__=="__main__":
    require(sys.argv[1] in ("check","verify"),"mode")
    (check if sys.argv[1]=="check" else verify)(*map(Path,sys.argv[2:]))
