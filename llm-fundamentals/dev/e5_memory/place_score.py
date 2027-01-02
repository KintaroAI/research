"""F640. Endpoint retention after changing only arrival order."""
from pathlib import Path
import sys

import numpy as np

from .audit import load, log, require, save
from .cap_cost import check_cost
from .cap_score import GRAPHS
from .dual_placement import N, QUERIES, orders
from .graph_gate import GROUPS, examples, reference
from .graph_score import evaluate, paired, timed
from .model import digest
from .place_gate import verify


TREES = ("WideTime","WideNear","Dual")
ARMS = ("Flat",*TREES,*GRAPHS)


def endpoint(folder):
    trial = [r for r in log(folder/"results.jsonl") if r["n"]==N]
    require([r["i"] for r in trial]==list(range(QUERIES)),("endpoint",folder))
    return trial


def canonical(refs,trees,rows,order):
    """Tree results are already canonical. Graph positions need exactly one conversion."""
    ranks = {"Flat":[refs[N,i]["Flat"]["ranking"] for i in range(QUERIES)]}
    ranks.update({a:[r[a]["ranking"] for r in trees] for a in TREES})
    for arm in GRAPHS:
        ids = np.asarray([r[arm]["ranking"] for r in rows],dtype=np.int64)
        require(ids.shape==(QUERIES,4) and 0<=ids.min() and ids.max()<N,"position IDs")
        ranks[arm] = order[ids].tolist()
    return ranks


def bill(folder,base,rows):
    stats = np.load(folder/"inserts.npy")
    work = check_cost(stats,rows,N)
    native = np.load(base/"inserts.npy")
    cost = {"Flat":dict(build=0,queries=N*QUERIES,total=N*QUERIES)}
    for arm in GRAPHS:
        writes = stats if arm=="Bound" else native
        build = timed(*writes[:,:2].T)
        lookups = timed([r[arm]["reads"] for r in rows],[r[arm]["ns"] for r in rows])
        total = build["total"]+lookups["total"]
        cost[arm] = dict(build=build["total"],queries=lookups["total"],total=total,
                         insertion=build,search=lookups)
    require(cost["Bound"]["total"]==work["reads"]<=work["bound"],"cost discrepancy")
    return cost,work


def paired_old(values,success,interval):
    for a,y in success.items():
        values[a]["retention"] = interval(y,success["Flat"])
        for b in ("H32","Same","Dual","Bound"):
            values[a]["vs_"+b.lower()] = interval(y.astype(int)-success[b],success["Flat"])


def across(trials):
    result = {}
    old = trials[0]["Flat"]
    require(all(np.array_equal(r["Flat"],old) for r in trials),"changed reference")
    for a in ARMS:
        counts = np.stack([t[a][old] for t in trials]).sum(axis=0)
        hist = np.bincount(counts,minlength=5).tolist()
        result[a] = dict(kept=hist[4],union=sum(hist[1:]),hist=hist)
    return result


def score(prior,stock,cap,dual,out,spec,archive):
    verify(prior,stock,cap,dual,out,spec,archive)
    for f,h in load(out/"replay.json")["files"].items():
        require(digest(out/f)==h,"changed replay")
    refs = reference(prior)
    panel = load(prior/"panel.json")
    groups = {g:[i for i,p in enumerate(panel) if p["group"]==g] for g in GROUPS}
    groups["first"] = list(examples(panel).values())
    interval = paired(panel,groups["old"],seed=640)
    hits = {g:[] for g in groups}
    placements = {}
    passed = True
    for name,order in orders().items():
        first = name=="original"
        folder = cap if first else out/name
        base = stock if first else folder/"stock"
        if not first:
            require(np.array_equal(order,np.load(folder/"placement.npy")),"order")
            replay = load(folder/"replay.json")
            require(replay["queries"]==QUERIES and replay["checks"]==4*QUERIES,"replay coverage")
            for f,h in replay["files"].items():
                require(digest(folder/f)==h,("replay drift",name,f))
        rows = endpoint(folder)
        rankings = canonical(refs,endpoint(dual/name),rows,order)
        cost,work = bill(folder,base,rows)
        current = placements[name] = dict(cost=cost,work=work)
        for g,indices in groups.items():
            values,success = evaluate(panel,indices,{a:[r[i] for i in indices] for a,r in rankings.items()})
            if g=="old":
                paired_old(values,success,interval)
            current[g] = values
            hits[g].append(success)
        kept = current["old"]["Bound"]["kept"]
        require(current["old"]["Flat"]["kept"]==580,"change in denominator")
        passed &= kept>=522 and cost["Bound"]["total"]<cost["Flat"]["total"]
        print(name,{a:current["old"][a]["kept"] for a in ARMS},cost["Bound"]["total"],flush=True)
    common = {g:across(rows) for g,rows in hits.items()}
    save(out/"summary.json",dict(placements=placements,common=common,passed=passed,draws=20000,seed=640))
    print("All four",common["old"]["Bound"],"per-order passed",passed)


if __name__=="__main__":
    score(*map(Path,sys.argv[1:]))
