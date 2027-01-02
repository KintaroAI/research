"""F649. Verify exactly the same eight snapshots and old answers before extending search."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sys

import numpy as np

from .audit import require,load
from .campaign import Setup,verify as admitted
from .cap_gate import probes
from .cap_index import Index,budget
from .cap_replay import snapshot
from .dual_placement import orders,N,QUERIES
from .edge_gate import baseline,previous
from .graph_gate import GROUPS,inputs,reference,examples,disjoint,check_answer
from .model import digest
from .pending import query,check_prefix
from .place_gate import controls,damaged
from .place_score import endpoint

PIN = "f9dd06dade54ba66bc3361e48bff773b00a53077461630590146c1eea1043d36"
EXPECTED = {"Cheap":([545,514,519,517],458),"Path":([549,509,520,527],460)}


def roots(cap,place,edge):
    return {(g,k):baseline(cap,place,k) if g=="Cheap" else edge/k for g in EXPECTED for k in orders()}


def frozen(stock,cap,dual,place,edge,archive):
    snaps = previous(stock,cap,dual,place,archive)
    require(digest(edge/"audit.json")==PIN,"F642 audit")
    for path in (edge/"audit.json",edge/"replay.json",*(edge/k/"replay.json" for k in orders())):
        for f,h in load(path)["files"].items():
            require(digest(path.parent/f)==h,("F642 source changed",path,f))
    for k,order in orders().items():
        require(np.array_equal(np.load(edge/k/"placement.npy"),order),"Path arrival IDs")
    return snaps[0]


def small(out,x,cues,panel):
    n = 1024
    first = examples(panel)
    wrong = disjoint(panel,first)
    result = {a:[0,0] for a in ("Pending","Shift")}
    with closing(Index(out,N)) as tree:
        for i,v in enumerate(x[:n]):
            tree.add(i,v)
        for target,i in first.items():
            q = cues[i]
            ref = tree.query(q,trace=True)
            trace = tree.trace
            for a in result:
                row = query(tree,q,shift=a=="Shift")
                check_prefix(row,ref,trace)
                ids,d,c = row[0]
                check_answer(x[:n],q,(ids,d,c["reads"],c["ns"]))
                require(c["reads"]<=budget(n),"early limit")
                result[a][0] += int(target in ids)
                result[a][1] += int(wrong[target] in ids)
    return result


def check(prior,stock,cap,dual,place,edge,out,spec,archive):
    gate = Setup(out,spec)
    first = frozen(stock,cap,dual,place,edge,archive)
    probes(out,stock,gate)
    tests = load(out/"cap_build.json")["pending"]
    for k in ("streams","queries","prefixes","chain","shift","cut","tie"):
        gate.passed("pending",k,tests[k])
    x,cues,panel = inputs(prior)
    refs = reference(prior)
    early = controls(out,stock,first,x,cues,panel,refs)
    require(early==load(cap/"qualification.json")["initial"],"early controls changed")
    early.update(small(out,x,cues,panel))
    for a,(hits,displaced) in early.items():
        require(hits>=.8*192 and displaced<=.05*192,("prefix",a))
        gate.passed("cues",a,192)
    print("real and displaced",early,flush=True)
    old = [i for i,r in enumerate(panel) if r["group"]=="old" and
           r["support"][0] in refs[N,i]["Flat"]["ranking"]]
    require(len(old)==580,"old eligibility")
    mapping = orders()
    wrong = {k:damaged(panel,refs,old,v) for k,v in mapping.items() if k!="original"}
    require(np.array_equal(mapping["original"],np.arange(N)),"original address mismatch")
    for k,n in GROUPS.items():
        gate.passed("coverage",k,n)
    for k,n in (("records",len(x)),("cues",len(cues)),("old",len(old)),("orders",len(mapping))):
        gate.passed("workload",k,n)

    def replay(item):
        (g,k),src = item
        rows = endpoint(src)
        meta = load(src/"snapshots.json")[-1]
        order = mapping[k]
        proof = snapshot(out,src,meta,x[order],cues,rows,None,False)
        require(proof["trace_scores"]==sum(r["Bound"]["reads"] for r in rows),"query work")
        hits = {i for i in old if panel[i]["support"][0] in order[rows[i]["Bound"]["ranking"]]}
        print("replayed",g,k,len(hits),flush=True)
        return g,k,proof,hits

    proofs = {g:{} for g in EXPECTED}
    kept = {g:[] for g in EXPECTED}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for g,k,p,h in pool.map(replay,roots(cap,place,edge).items()):
            proofs[g][k] = p
            kept[g].append(h)
    for g,sets in kept.items():
        require(([len(s) for s in sets],len(set.intersection(*sets)))==EXPECTED[g],("old hits",g))
        gate.passed("replay",g,len(sets)*QUERIES)
    gate.finish(["cap_build.json","cap_probe.json","cap.so"],initial=early,previous=PIN,
                damaged=wrong,replay=proofs)


def verify(prior,stock,cap,dual,place,edge,out,spec,archive):
    proof = admitted(out,spec)
    require(proof["previous"]==PIN,"changed prior")
    frozen(stock,cap,dual,place,edge,archive)
    inputs(prior)
    reference(prior)
    return proof


if __name__=="__main__":
    require(sys.argv[1] in ("check","verify"),"gate mode")
    (check if sys.argv[1]=="check" else verify)(*map(Path,sys.argv[2:]))
