"""F649. Unseal labels only after immutable choices and independent base replays."""
from pathlib import Path
import sys

import numpy as np

from .audit import require,save,load
from .cap_index import budget
from .dual_placement import N,QUERIES,orders
from .graph_gate import GROUPS,reference
from .graph_score import distribution,evaluate,paired
from .pending_gate import EXPECTED,verify,roots
from .pending_run import ARMS,manifest
from .place_score import endpoint


def ranks(refs,old,rows,order):
    require([r["i"] for r in rows]==list(range(QUERIES)),"query IDs")
    result = dict(Flat=[refs[N,i]["Flat"]["ranking"] for i in range(QUERIES)],
                  Base=order[[r["Bound"]["ranking"] for r in old]].tolist())
    for a in ARMS:
        result[a] = order[[r[a]["answer"]["ranking"] for r in rows]].tolist()
        result["Match"+a] = order[[r["matched"][a] for r in rows]].tolist()
    return result


def changes(a,b,flat,keys):
    def selected(m):
        return [keys[i] for i in np.flatnonzero(m&flat)]
    return dict(gained=selected(a&~b),lost=selected(b&~a),common=selected(a&b))


def cost(src,old,rows,live,replay):
    stats = np.load(src/"inserts.npy")
    require(len(stats)==N,"writes")
    build = int(stats[:,0].sum())
    graph = live["result"]["stats"]
    b = budget(N)
    require(b==1010 and graph["n"]==N,"snapshot")
    result = dict(build=build,graph=graph,trace_buffer_bytes=b*(16+8*4),
                  matched=distribution([r["matched"]["reads"] for r in rows]))
    for a in ("Base",*ARMS):
        work = [r["Bound"] for r in old] if a=="Base" else [r[a]["answer"] for r in rows]
        require(all(r["budget"]==b and 4<=r["reads"]<=b for r in work),"read cap")
        totals = {k:sum(r[k] for r in work) for k in work[0] if k not in ("ranking","distances")}
        cost = result[a] = dict(stats=totals,query=distribution([r["reads"] for r in work]),
                                total=build+totals["reads"],at_cap=sum(r["reads"]==b for r in work))
        if a!="Base":
            cost["detail"] = {k:sum(r[a]["extra"][k] for r in rows) for k in rows[0][a]["extra"]}
            checked = cost["replay"] = replay["result"][a]
            require(checked["queries"]==QUERIES and
                    checked["prefix_reads"]==result["Base"]["stats"]["reads"] and
                    all(totals[k]==checked[k] for k in ("reads","queue_checks","queue_writes",
                                                          "edge_reads","upper","base")),"walk ledger")
    return result


def score(g,paths,panel,refs,out,live,replay):
    cases = {key:[i for i,r in enumerate(panel) if r["group"]==key] for key in GROUPS}
    interval = paired(panel,cases["old"],seed=649)
    masks = {k:[] for k in cases}
    placements = {}
    for name,order in orders().items():
        src = paths[g,name]
        old = endpoint(src)
        directory = out/g/name
        rows = load(directory/"records.json")
        ranking = ranks(refs,old,rows,order)
        idx = g+"/"+name
        p = placements[name] = dict(cost=cost(src,old,rows,live[idx],replay[idx]))
        for group,keys in cases.items():
            sliced = {a:[r[i] for i in keys] for a,r in ranking.items()}
            p[group],flags = evaluate(panel,keys,sliced)
            masks[group].append(flags)
        flags = masks["old"][-1]
        p["changes"] = changes(flags["Pending"],flags["Base"],flags["Flat"],cases["old"])
        diag = load(directory/"paths.json")
        del diag["rows"]
        p["diagnosis"] = diag
        require(diag["prefix"]["hits"]==p["old"]["Base"]["kept"] and
                diag["pending"]["hits"]==p["old"]["Pending"]["kept"] and
                all(diag[k]==len(p["changes"][k]) for k in ("gained","lost")),"miss diagnostic")
        print(g,name,"old retained",{a:p["old"][a]["kept"] for a in flags})
    common = {}
    for group,orders_ in masks.items():
        shared = {a:np.logical_and.reduce([r[a] for r in orders_]) for a in orders_[0]}
        common[group] = {a:dict(all=int(ok.sum()),kept=int((ok&shared["Flat"]).sum()))
                         for a,ok in shared.items()}
        if group=="old":
            old = shared
    require(([v["old"]["Base"]["kept"] for v in placements.values()],
             common["old"]["Base"]["kept"])==EXPECTED[g],"baseline")
    gain = interval(old["Pending"].astype(int)-old["Base"],old["Flat"])
    matched = interval(old["MatchPending"].astype(int)-old["MatchShift"],old["Flat"])
    floor = min(v["old"]["Pending"]["kept"] for v in placements.values())>=522
    passed = floor and gain["ci95"][0]>0 and matched["ci95"][0]>0
    print(g,common["old"],gain,matched,"passed",passed)
    return dict(placements=placements,common=common,vs_base=gain,vs_shift=matched,passed=passed,
                changes=changes(old["Pending"],old["Base"],old["Flat"],cases["old"]),
                matched=changes(old["MatchPending"],old["MatchShift"],old["Flat"],cases["old"]))


def run(prior,stock,cap,dual,place,edge,out,spec,archive):
    verify(prior,stock,cap,dual,place,edge,out,spec,archive)
    require(not (out/"summary.json").exists(),"fresh scoring")
    live,replay = (manifest(out,m)["records"] for m in ("live","replay"))
    panel = load(prior/"panel.json")
    refs = reference(prior)
    paths = roots(cap,place,edge)
    summary = {g:score(g,paths,panel,refs,out,live,replay) for g in EXPECTED}
    summary["additional_queue_bytes"] = load(out/"cap_build.json")["pending"]["pending_bytes"]
    save(out/"summary.json",summary)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
