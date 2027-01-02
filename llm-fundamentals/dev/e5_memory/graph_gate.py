"""F631. Qualify source identity, graph instrumentation and available prefixes."""
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .audit import load, log, require
from .campaign import Setup, verify
from .growth import D, SIZES, dot, exact
from .growth_gate import complete, inputs
from .model import digest

REF = "7ac09ea56018db8bbdaf69b28b882424ca10e134deb04b0a215a7733aee12064"
COST = "d7068ec233ef8fd4ec39c76665426abb2cefb800f3cdb5cc1c448e2195e366e6"
SOURCE = "cb6d037eedebb34a7134e7dc78966441dfd04c9cf5ee93911be911ced951c44c"
GROUPS = dict(old=638, newer=168, two=64, three=32, four=32)
WIDTHS = (16,32,64,128)


def available(n):
    return 934 if n==SIZES[-1] else 766


def reference(prior):
    require(digest(prior/"results.jsonl")==REF and digest(prior/"cost.json")==COST,
            "different F624 reference")
    rows = {(r["n"],r["i"]):r for r in log(prior/"results.jsonl")}
    require(list(rows)==[(n,i) for n in SIZES for i in range(available(n))], "trials")
    return rows


def examples(panel):
    groups = Counter()
    first = {}
    for i,p in enumerate(panel):
        ids,g = p["support"],p["group"]
        groups[g] += 1
        require((g=="newer")== (i>=766) and all(0<=j<(131072 if g=="newer" else 1024)
                for j in ids) and 0<len(ids)==len(set(ids))<=4, "visibility")
        wrong = [j for j in range(8) if j not in ids]
        require(complete(ids+wrong,ids) and not complete(ids[:-1]+wrong,ids), "chain scoring")
        if g=="old":
            first.setdefault(ids[0],i)
    require(groups==GROUPS and len(first)==192, "panel changed")
    return first


def disjoint(panel,first):
    # Same permutation as F624, independent of all returned IDs.
    article = {k:panel[i]["article"] for k,i in first.items()}
    ids = sorted(first,key=lambda k:(article[k],first[k]))
    offset = len(ids)//2
    rotated = dict(zip(ids,ids[offset:]+ids[:offset]))
    require(all(article[k]!=article[v] for k,v in rotated.items()), "related swap")
    return rotated


def check_answer(x,q,response):
    ids,values,reads,ns = response
    require(0<len(ids)==len(values)==len(set(ids))==min(4,len(x))
            and 0<=min(ids)<=max(ids)<len(x) and reads>=len(ids) and ns>=0, "address")
    require(values==sorted(values), "native order")
    delta = float(np.max(abs(dot(x[ids],q)-(1-np.array(values)))))
    require(delta<=2e-6,"native distance")
    return delta


def synthetic(out):
    from .graph_index import Index, scan
    x = np.eye(64,D,dtype=np.float32)
    with TemporaryDirectory() as folder:
        snap = Path(folder)/"previous.bin"
        a,b = Index(out,64),Index(out,64)
        for i in range(32):
            require(a.add(i,x[i])[0]==b.add(i,x[i])[0], "repeat construction")
            if not i:
                require(a.search(x[0],32)[:3]==([0],[0.0],2),"one-node count")
        # Many tied results. Compute past queries independently of insertion suffix.
        before = [a.search(q,32)[:3] for q in x]
        require(before==[b.search(q,32)[:3] for q in x],"tied repeat")
        require(all(z[0][0]==i for i,z in enumerate(before[:32])), "self")
        require(all(max(z[0])<32 and z[1]==[1.]*4 for z in before[32:]),"absent targets")
        a.save(snap)
        for i in range(32,64):
            a.add(i,x[i])
            b.add(i,-x[i])
        # Avoid assuming every orthogonal node remains connected at small ef.
        require(a.search(x[32],64)[1][0]==0.0 and b.search(x[32],64)[1][0]==1.0,
                "changed target")
        past = Index(out,64,path=snap)
        require(before==[past.search(q,32)[:3] for q in x],"old copy")
        for obj in (a,b,past):
            obj.close()
    answer = scan(out,x,x[-1])
    check_answer(x,x[-1],answer)
    require(answer[2]==len(x) and answer[0][0]==63,"full scan")


def trusted(out,archive):
    build = load(out/"build.json")
    require(build["archive_sha256"]==digest(archive)==SOURCE and
            build["sha256"]==digest(out/"graph.so") and
            (build["insertions"],build["queries"])==(512,49), "native build")
    return build


def qualify(prior,out,spec,archive):
    from .graph_index import Index
    gate = Setup(out,spec)
    build = trusted(out,archive)
    gate.passed("count","insertion",build["insertions"])
    gate.passed("count","query",build["queries"])
    synthetic(out)
    gate.passed("versions","synthetic",4)
    x,cues,panel = inputs(prior)
    ref = reference(prior)
    first = examples(panel)
    for name,count in (("entries",len(x)),("cues",len(cues)),("queries",len(ref))):
        gate.passed("workload",name,count)
    for name,count in GROUPS.items():
        gate.passed("coverage",name,count)
    old = [p["support"][0] in ref[SIZES[-1],i]["Flat"]["ranking"]
           for i,p in enumerate(panel) if p["group"]=="old"]
    require(sum(old)==580, "changed F624 old hits")
    gate.passed("known","old",len(old))
    change = disjoint(panel,first)
    small = x[:1024]
    index = Index(out,len(x))
    for i,v in enumerate(small):
        index.add(i,v)
    deviation = 0
    scores = {a:[0,0] for a in ("exact","graph")}
    for t,i in first.items():
        gold = exact(small,cues[i])["ranking"]
        require(gold==ref[1024,i]["Flat"]["ranking"],"F624 flat")
        ans = index.search(cues[i],32)
        deviation = max(deviation,check_answer(small,cues[i],ans))
        for a,ids in (("exact",gold),("graph",ans[0])):
            scores[a][0] += t in ids
            scores[a][1] += change[t] in ids
    index.close()
    gate.passed("valid","first",len(first))
    print("initial original, displaced:",scores,"error",deviation,flush=True)
    for arm,(good,bad) in scores.items():
        if good>=.8*len(first) and bad<=.05*len(first):
            gate.passed("cue",arm,len(first))
        else:
            gate.rows.append(dict(metric="cue",group=arm,value=0,count=len(first)))
    gate.finish(("graph.so","build.json"),initial=scores,max_error=deviation,
                reference=REF,cost=COST,archive=SOURCE)


if __name__=="__main__":
    action = sys.argv[1]
    prior,out,spec,archive = map(Path,sys.argv[2:])
    if action=="check":
        qualify(prior,out,spec,archive)
    else:
        require(action=="verify","action")
        trusted(out,archive)
        verify(out,spec)
        reference(prior)
        inputs(prior)
