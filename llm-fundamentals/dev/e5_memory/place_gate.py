"""F640. Certify that a changed order changes no exact answer or score definition."""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np

from .audit import require, load, log
from .campaign import Setup, verify as qualified
from .cap_gate import pinned, probes, open_stock
from .cap_index import Index, budget
from .dual_placement import N, QUERIES, certify, orders
from .graph_gate import GROUPS, examples, disjoint, inputs, reference, check_answer
from .growth import exact
from .growth_gate import complete
from .model import digest


DUAL = {
    "summary.json":"8b1782bf98f511476fae5ab2b3148d0bb5c759efffa6938d948b50236f74590e",
    "audit.json":"2e4e22ecabe1a9c866332caaa3e549450d2b514b87e92352004c0c4c123e9530",
    "replay.json":"9732478d27f9fa59b7b8e686e40c6442f4d14b23ee019d3f6e42d252f82ba8ed",
    "qualification.json":"4117133e183b5c027417caa2ee4b49ae8625d64c4852e561d116e1ff991fc0a4",
}

CAP = {
    "summary.json":"1c4a4dc81e57fc251750eb83540d73a5f1e75806de57d1abc8ce1fc97cd35eb0",
    "audit.json":"ccc05142894a2cd3e666ad1b161f8e0fe7e3a684cb271a15b4a037385ee270f7",
    "replay.json":"b849d5916d880aa29473a6913d07e8ec98db6fb9bc306a1cc8ad1572a3684a78",
    "qualification.json":"9444bd29af1e4d5b812401e101d51dae932db99c415029406d56c88073c2db98",
}


def sources(stock,cap,dual,archive):
    snaps = pinned(stock,archive)
    for root,pins in ((cap,CAP),(dual,DUAL)):
        for f,h in pins.items():
            require(digest(root/f)==h,("source mismatch",root,f))
    for f,h in load(cap/"summary.json")["files"].items():
        require(digest(cap/f)==h,("cap mismatch",f))
    for name,record in load(dual/"replay.json").items():
        require(name in orders(),"unknown placement")
        for f,h in record["files"].items():
            require(digest(dual/name/f)==h,("dual mismatch",name,f))
    return snaps


def controls(out,stock,snap,x,cues,panel,refs):
    first = examples(panel)
    displaced = disjoint(panel,first)
    n = snap["n"]
    require(n==1024,"expected early prefix")
    initial = {k:[0,0] for k in ("Flat","H32","Same","Bound")}
    with closing(Index(out,N)) as tree, closing(open_stock(out,stock,snap)) as base:
        for i,row in enumerate(x[:n]):
            tree.add(i,row)
        tree.audit(x[:n])
        for target,i in first.items():
            q = cues[i]
            flat = exact(x[:n],q)["ranking"]
            require(flat==refs[n,i]["Flat"]["ranking"],"flat prefix")
            ranks = {"Flat":flat}
            for name,(ids,dist,cost) in (("H32",base.stock_probe(q)[0]),
                                         ("Same",base.query(q)),("Bound",tree.query(q))):
                check_answer(x[:n],q,(ids,dist,cost["reads"],cost["ns"]))
                require(name=="H32" or cost["reads"]<=budget(n),"initial ceiling")
                ranks[name] = ids
            for name,ids in ranks.items():
                initial[name][0] += int(target in ids)
                initial[name][1] += int(displaced[target] in ids)
    return initial


def damaged(panel,refs,truth,permutation):
    """Wrong reader takes insertion indices as persistent addresses."""
    index = np.empty(N,dtype=np.int64)
    index[permutation] = np.arange(N)
    count = 0
    for i in truth:
        ranked = refs[N,i]["Flat"]["ranking"]
        local = index[ranked]
        require(np.array_equal(permutation[local],ranked),"inverse")
        count += int(complete(local,panel[i]["support"]))
    require(count<=len(truth)*.05,"damaged IDs still give hits")
    return count


def check(prior,stock,cap,dual,out,spec,archive):
    gate = Setup(out,spec)
    snaps = sources(stock,cap,dual,archive)
    probes(out,stock,gate)
    x,cues,panel = inputs(prior)
    refs = reference(prior)
    initial = controls(out,stock,snaps[0],x,cues,panel,refs)
    require(initial==load(cap/"qualification.json")["initial"],"early control changed")
    for name,(a,b) in initial.items():
        require(a>=.8*192 and b<=.05*192,"prefix signals")
        gate.passed("cues",name,192)
    for name,n in GROUPS.items():
        gate.passed("coverage",name,n)
    truth = [i for i,p in enumerate(panel) if p["group"]=="old" and
             complete(refs[N,i]["Flat"]["ranking"],p["support"])]
    require(len(truth)==580,"old eligibility")
    prior_graphs = [r for r in log(cap/"results.jsonl") if r["n"]==N]
    require([r["i"] for r in prior_graphs]==list(range(QUERIES)),"original graph order")
    for arm,k in (("H32",561),("Bound",545)):
        kept = sum(complete(prior_graphs[i][arm]["ranking"],panel[i]["support"]) for i in truth)
        require(kept==k,("original result",arm))
        gate.passed("prior",arm,kept)
    mapping = orders()
    wrong = {}
    for name,order in mapping.items():
        if name!="original":
            wrong[name] = damaged(panel,refs,truth,order)
            gate.passed("mapping",name,len(truth))
    print("damaged",wrong,flush=True)
    result = certify(x,cues,refs,mapping)
    require(result==load(dual/"qualification.json")["placement"]
            and result["minimum_gap"]>0 and not result["reordered"],"exact order has changed")
    for k,v in (("entries",len(x)),("cues",len(cues)),("orders",len(mapping)),("flat",len(truth))):
        gate.passed("pinned",k,v)
    gate.finish(["cap.so","cap_build.json","cap_probe.json"],placement=result,damaged=wrong,
                initial=initial,dual=DUAL,cap=CAP)


def verify(prior,stock,cap,dual,out,spec,archive):
    proof = qualified(out,spec)
    sources(stock,cap,dual,archive)
    require(proof["dual"]==DUAL and proof["cap"]==CAP,"previous evidence")
    inputs(prior)
    reference(prior)


if __name__=="__main__":
    require(sys.argv[1] in ("check","verify"),"gate mode")
    (check if sys.argv[1]=="check" else verify)(*map(Path,sys.argv[2:]))
