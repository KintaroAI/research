"""F652. Account for all three live policies and equal-call truncations."""
from pathlib import Path
import sys

import numpy as np

from .audit import require,save,load
from .cap_index import budget
from .deferred import POLICIES
from .deferred_gate import EXPECTED,verify
from .dual_placement import N,QUERIES,orders
from .graph_gate import GROUPS,reference
from .graph_score import distribution,evaluate,paired
from .pending_gate import roots
from .pending_run import manifest
from .pending_score import changes


def ranks(refs,rows,order):
    def addresses(ids):
        require(0<len(ids)<=4 and 0<=min(ids) and max(ids)<N,"selection")
        # Pad only after translating the real IDs. No target or flat result contains -1.
        return order[ids].tolist()+[-1]*(4-len(ids))
    require([r["i"] for r in rows]==list(range(QUERIES)),"query IDs")
    result = dict(Flat=[refs[N,i]["Flat"]["ranking"] for i in range(QUERIES)],
                  Semantic=[addresses(r["semantic"]) for r in rows])
    for a in POLICIES:
        result[a] = [addresses(r[a]["answer"]["ranking"]) for r in rows]
        result["Match"+a] = [addresses(r["matched"][a]) for r in rows]
    return result


def cost(src,rows,live,replay):
    stats = np.load(src/"inserts.npy")
    require(len(stats)==N,"write coverage")
    build = int(stats[:,0].sum())
    graph = live["result"]["stats"]
    b = budget(N)
    require(b==1010 and graph["n"]==N,"snapshot")
    result = dict(build=build,graph=graph,trace_buffer_bytes=b*(16+9*4),
                  matched=distribution([r["matched"]["reads"] for r in rows]),
                  semantic=distribution([r["Deferred"]["extra"]["semantic_prefix_reads"] for r in rows]))
    for a in POLICIES:
        work = [r[a]["answer"] for r in rows]
        require(all(r["budget"]==b and 0<r["reads"]<=b for r in work),"read cap")
        checked = replay["result"][a].copy()
        walks = checked.pop("history")
        checked.update(query=distribution([r["reads"] for r in work]),total=build+checked["reads"],
                       routes=walks["totals"])
        result[a] = checked
        require(checked["queries"]==QUERIES and checked["reads"]==checked["query"]["total"]
                and all(checked[k]==sum(r[k] for r in work) for k in ("queue_checks","queue_writes",
                        "edge_reads","upper","base","expansions","visit_reads")),"walk ledger")
    return result


def score(g,paths,panel,refs,out,live,replay):
    cases = {key:[i for i,r in enumerate(panel) if r["group"]==key] for key in GROUPS}
    interval = paired(panel,cases["old"],seed=652)
    masks = {k:[] for k in cases}
    placements = {}
    for name,order in orders().items():
        src = paths[g,name]
        rows = load(out/g/name/"records.json")
        ranking = ranks(refs,rows,order)
        idx = g+"/"+name
        p = placements[name] = dict(cost=cost(src,rows,live[idx],replay[idx]))
        for group,keys in cases.items():
            sliced = {a:[r[i] for i in keys] for a,r in ranking.items()}
            p[group],flags = evaluate(panel,keys,sliced)
            masks[group].append(flags)
        flags = masks["old"][-1]
        p["changes"] = changes(flags["Deferred"],flags["Pending"],flags["Flat"],cases["old"])
        for a in POLICIES:
            require(p["old"][a]["kept"]==p["cost"][a]["routes"]["hit"],"discovery tally")
        hist = replay[idx]["result"]["Pending"]["history"]["examples"]
        p["chain_losses"] = sum("chain" in hist[str(i)]["links"] for i in p["changes"]["lost"])
        print(g,name,"old retained",{a:p["old"][a]["kept"] for a in flags})
    common = {}
    for group,trials in masks.items():
        shared = {a:np.logical_and.reduce([r[a] for r in trials]) for a in trials[0]}
        common[group] = {a:dict(all=int(ok.sum()),kept=int((ok&shared["Flat"]).sum()))
                         for a,ok in shared.items()}
        if group=="old":
            old = shared
    require(([v["old"]["Pending"]["kept"] for v in placements.values()],
             common["old"]["Pending"]["kept"])==EXPECTED[g],"baseline")
    effects = {}
    passed = True
    for prefix,label in (("",""),("Match","matched_")):
        target = prefix+"Deferred"
        for k,p in placements.items():
            passed &= p["old"][target]["kept"]>=(558 if k=="original" else 522)
        for a in ("Pending","Last"):
            name = label+"vs_"+a.lower()
            contrast = old[target].astype(int)-old[prefix+a]
            effects[name] = interval(contrast,old["Flat"])
            passed &= effects[name]["ci95"][0]>0
    print(g,common["old"],effects,"passed",passed)
    return dict(placements=placements,common=common,passed=passed,**effects,
                changes=changes(old["Deferred"],old["Pending"],old["Flat"],cases["old"]),
                matched=changes(old["MatchDeferred"],old["MatchPending"],old["Flat"],cases["old"]))


def run(prior,stock,cap,dual,place,edge,pending,out,spec,archive):
    verify(prior,stock,cap,dual,place,edge,pending,out,spec,archive)
    require(not (out/"summary.json").exists(),"fresh scoring")
    live,replay = (manifest(out,m)["records"] for m in ("live","replay"))
    panel = load(prior/"panel.json")
    refs = reference(prior)
    paths = roots(cap,place,edge)
    doc = {g:score(g,paths,panel,refs,out,live,replay) for g in EXPECTED}
    build = load(out/"cap_build.json")
    doc.update(queue_bytes=build["pending"]["pending_bytes"],fifo_bytes=build["deferred"]["fifo_bytes"])
    save(out/"summary.json",doc)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
