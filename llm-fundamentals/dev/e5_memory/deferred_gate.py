"""F652. Pin every Pending call and admission before changing edge order."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from .audit import require,load
from .campaign import Setup,verify as admitted
from .cap_gate import probes
from .cap_index import Index
from .cap_replay import match
from .deferred import POLICIES,query,check_pending
from .dual_placement import orders,N,QUERIES
from .graph_gate import GROUPS,inputs,reference,examples,disjoint,check_answer
from .model import digest
from .pending import query as original,EXTRA_FIELDS
from .pending_gate import frozen,roots
from .place_gate import damaged

PIN = "f97c5e746342b072fa2c51f0dc664ad5ba9de2675f385cc3590c2e28214996c3"
EXPECTED = {"Cheap":([558,520,535,530],482),"Path":([558,521,535,537],488)}


def sources(stock,cap,dual,place,edge,pending,archive):
    frozen(stock,cap,dual,place,edge,archive)
    require(digest(pending/"audit.json")==PIN,"F649 audit")
    for f,h in load(pending/"audit.json")["files"].items():
        require(digest(pending/f)==h,("F649 outputs",f))
    return load(pending/"qualification.json")["replay"]


def small(out,x,cues,panel):
    first = examples(panel)
    wrong = disjoint(panel,first)
    result = {a:[0,0] for a in POLICIES}
    with closing(Index(out,N)) as tree:
        for i,v in enumerate(x[:1024]):
            tree.add(i,v)
        for target,i in first.items():
            q = cues[i]
            ref = original(tree,q)
            for a in POLICIES:
                row = query(tree,q,a)
                if a=="Pending":
                    check_pending(row,ref)
                ids,d,c = row[0]
                check_answer(x[:1024],q,(ids,d,c["reads"],c["ns"]))
                result[a][0] += int(target in ids)
                result[a][1] += int(wrong[target] in ids)
    return result


def replay(g,k,src,prior,pending,out,stamp):
    path = src/f"snapshot_{N}.bin"
    require(digest(path)==stamp,"graph mismatch")
    folder = pending/g/k
    rows = load(folder/"records.json")
    cues = np.load(prior/"cues.npy")
    with np.load(folder/"Pending.npz") as data:
        t = dict(data)
    order = orders()[k]
    answers = []
    with closing(Index(out,N,path=path)) as tree:
        for i,r in enumerate(rows):
            item = r["Pending"]
            answer,trace,events,extra = query(tree,cues[i],"Pending")
            match(item["answer"],answer,N,i,"Pending")
            s = slice(*t["offsets"][i:i+2])
            levels,left,ids,dist = zip(*trace,strict=True)
            require(i==r["i"] and set(left)=={-1} and
                    all(extra[key]==item["extra"][key] for key in EXTRA_FIELDS) and
                    np.array_equal(events[:,:8],t["events"][s]) and np.all(events[:,8]==-1)
                    and np.array_equal(levels,t["levels"][s]) and np.array_equal(ids,t["ids"][s])
                    and np.array_equal(dist,t["distances"][s]),(g,k,i,"F649 trace"))
            answers.append(order[answer[0]].tolist())
    require(len(answers)==QUERIES,"lookup coverage")
    return answers


def check(prior,stock,cap,dual,place,edge,pending,out,spec,archive):
    gate = Setup(out,spec)
    old = sources(stock,cap,dual,place,edge,pending,archive)
    probes(out,stock,gate)
    tests = load(out/"cap_build.json")["deferred"]
    for k in ("queries","policies","chain","cut","duplicate","bridge","tie"):
        gate.passed("policy",k,tests[k])
    x,cues,panel = inputs(prior)
    refs = reference(prior)
    early = small(out,x,cues,panel)
    for a,(hits,displaced) in early.items():
        require(hits>=.8*192 and displaced<=.05*192,("prefix",a))
        gate.passed("cues",a,192)
    print("early and displaced",early,flush=True)
    truth = [i for i,r in enumerate(panel) if r["group"]=="old" and
             r["support"][0] in refs[N,i]["Flat"]["ranking"]]
    require(len(truth)==580 and np.array_equal(cues,np.load(prior/"cues.npy")),"eligibility")
    mapping = orders()
    wrong = {k:damaged(panel,refs,truth,v) for k,v in mapping.items() if k!="original"}
    require(np.array_equal(mapping["original"],np.arange(N)),"unchanged arrivals")
    for k,n in GROUPS.items():
        gate.passed("coverage",k,n)
    for k,n in (("records",len(x)),("cues",len(cues)),("old",len(truth)),("orders",len(mapping))):
        gate.passed("workload",k,n)
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn")) as pool:
        runs = {(g,k):pool.submit(replay,g,k,src,prior,pending,out,old[g][k]["sha256"])
                for (g,k),src in roots(cap,place,edge).items()}
        for g in EXPECTED:
            sets = []
            for k in mapping:
                rank = runs[g,k].result()
                sets.append({i for i in truth if panel[i]["support"][0] in rank[i]})
            require(([len(s) for s in sets],len(set.intersection(*sets)))==EXPECTED[g],"prior hits")
            gate.passed("replay",g,QUERIES*len(sets))
    gate.finish(["cap_build.json","cap_probe.json","cap.so"],initial=early,previous=PIN,
                damaged=wrong,replay=old)


def verify(prior,stock,cap,dual,place,edge,pending,out,spec,archive):
    proof = admitted(out,spec)
    require(proof["previous"]==PIN and proof["replay"]==
            sources(stock,cap,dual,place,edge,pending,archive),"baseline drift")
    inputs(prior)
    reference(prior)
    return proof


if __name__=="__main__":
    require(sys.argv[1] in ("check","verify"),"mode")
    (check if sys.argv[1]=="check" else verify)(*map(Path,sys.argv[2:]))
