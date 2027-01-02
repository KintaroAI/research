"""F639. Compare actual hits and every charged operation at the same visible size."""
from pathlib import Path
import sys
import numpy as np

from .audit import log, load, save, require
from .campaign import verify
from .cap_cost import check_cost
from .cap_gate import pinned
from .cap_index import FIELDS
from .graph_gate import GROUPS,SIZES,available,reference
from .graph_score import evaluate,paired,timed
from .model import digest


GRAPHS = ("H32","Cut","Same","Bound")
ARMS = ("Flat","Time","Near",*GRAPHS)
FILES = ("results.jsonl","inserts.npy","snapshots.json","replay.json","cap_build.json",
         "cap_probe.json","qualification.json")


def assess(panel,keys,rows,arms,seed=639):
    rankings = {a:[rows[i][a]["ranking"] for i in keys] for a in arms}
    result,success = evaluate(panel,keys,rankings)
    if panel[keys[0]]["group"]=="old":
        interval = paired(panel,keys,seed=seed)
        base = success["Flat"]
        for a,z in success.items():
            v = result[a]
            v["retention"] = interval(z,base)
            v["vs_flat"] = interval(z.astype(int)-base)
            for arm in ("Time","Near","H32","Same","Cut","Bound"):
                if arm in arms:
                    v["vs_"+arm.lower()] = interval(z.astype(int)-success[arm],base)
    if "Native" in arms:
        for a in arms:
            result[a]["native_overlap"] = sum(len(set(b)&set(u))
                                               for b,u in zip(rankings["Native"],rankings[a]))
            result[a]["native_kept"] = int((success[a]&success["Native"]).sum())
    return result


def score(prior,stock,out,spec,archive):
    proof = verify(out,spec)
    pinned(stock,archive)
    replay = load(out/"replay.json")
    require(replay["checks"]==25184 and all(digest(out/p)==h for p,h in replay["files"].items())
            and all(digest(stock/p)==h for p,h in replay["stock_files"].items()),"replay")
    records = reference(prior)
    rows = list(log(out/"results.jsonl"))
    stats = np.load(out/"inserts.npy")
    work = check_cost(stats,rows,len(stats))
    writes = stats[:,[FIELDS.index(k) for k in ("reads","ns")]]
    previous = np.load(stock/"inserts.npy")
    panel = load(prior/"panel.json")
    for r in rows:
        records[r["n"],r["i"]].update({k:r[k] for k in GRAPHS})
    for r in log(stock/"native.jsonl"):
        records[r["n"],r["i"]]["Native"] = r
    scales = {}
    charged = dict.fromkeys(ARMS,0)
    last = 0
    for n,tree in zip(SIZES,load(prior/"cost.json"),strict=True):
        require(tree["n"]==n,"cost schedule")
        batch = [records[n,i] for i in range(available(n))]
        arms = (*ARMS,"Native") if n==SIZES[-1] else ARMS
        cost = dict(writes=timed(*writes[:n].T),increment=timed(*writes[last:n].T))
        last = n
        build = int(previous[:n,0].sum())
        cost["build"] = dict(Flat=0,Time=0,Near=tree["Near"]["comparisons"],H32=build,
                             Cut=build,Same=build,Bound=cost["writes"]["total"])
        for arm in arms:
            trial = [r[arm] for r in batch]
            times = [t["ns"] if "ns" in t else round(1.e6*t["ms"]) for t in trial]
            cost[arm] = timed([t["reads"] for t in trial],times)
            if arm!="Native":
                charged[arm]+=cost[arm]["total"]
                cost[arm].update(cumulative_queries=charged[arm],
                                 cumulative_total=cost["build"][arm]+charged[arm])
        scale = dict(cost=cost)
        for g in GROUPS:
            keys = [i for i in range(len(batch)) if panel[i]["group"]==g]
            if keys:
                scale[g] = assess(panel,keys,batch,arms)
        scales[n] = scale
        print("old",n,{k:scale["old"][k]["kept"] for k in ARMS},flush=True)
    end = scales[SIZES[-1]]
    require(end["cost"]["Bound"]["cumulative_total"]==work["reads"]<=work["bound"]
            and end["cost"]["Flat"]["cumulative_total"]==222038016,"charge totals")
    passed = end["old"]["Bound"]["kept"]>=522 and work["reads"]<222038016
    print("Passed",passed,"including inserts",work["reads"],"bound",work["bound"],flush=True)
    save(out/"summary.json",dict(scales=scales,work=work,seed=639,draws=20000,passed=passed,
                                files={f:digest(out/f) for f in FILES},initial=proof["initial"]))


if __name__=="__main__":
    score(*map(Path,sys.argv[1:]))
