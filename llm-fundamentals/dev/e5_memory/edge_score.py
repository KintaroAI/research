"""F642. Retention and paired differences across the same four arrivals."""
from pathlib import Path
import sys

import numpy as np

from .audit import require,load,save
from .dual_placement import orders,N,QUERIES
from .edge_gate import verify,baseline
from .edge_geometry import degrees,group
from .graph_gate import GROUPS,examples,reference
from .graph_score import evaluate,paired
from .model import digest
from .place_score import endpoint

ARMS = ("Flat","Same","Bound","Path")


def measure(folder,records,order,support,hit):
    counts,mutual = degrees(folder/f"snapshot_{N}.bin")
    pos = np.argsort(order)
    sizes = np.bincount(support,minlength=N)
    require(len(counts)==N and len(pos)==N and len(support)==len(hit),"graph geometry")
    active = np.flatnonzero(sizes)
    data = dict(overall=group(counts,range(N)),reciprocal=mutual,
                target=group(counts,pos[active]),
                kept=group(counts,pos[support[hit]]),lost=group(counts,pos[support[~hit]]),
                quartile=[group(counts,q) for q in np.array_split(np.arange(N),4)])
    data["distinct_zero_in"] = int((counts[pos[active],0]==0).sum())
    data["total_out"] = int(counts[:,1].sum())
    require(data["total_out"]==int(counts[:,0].sum()) and
            data["total_out"]<=records["edges"],"base edges")
    return data


def identity(summary,keys,panel,previous,rows,ref,order):
    ranks = {"Flat":[ref[N,i]["Flat"]["ranking"] for i in keys]}
    for a in ("Same","Bound","Path"):
        observed = rows if a=="Path" else previous
        field = "Bound" if a=="Path" else a
        ranks[a] = [order[observed[i][field]["ranking"]].tolist() for i in keys]
    detail,won = evaluate(panel,keys,ranks)
    if panel[keys[0]]["group"]=="old" and len(keys)==638:
        interval = paired(panel,keys,seed=642)
        for a,y in won.items():
            detail[a]["retention"] = interval(y,won["Flat"])
            detail[a]["vs_bound"] = interval(y.astype(int)-won["Bound"],won["Flat"])
        require(int((won["Flat"]&won["Bound"]).sum())==summary["old"]["Bound"]["kept"],
                "F640 old hits")
    return detail,won


def trade(wins):
    base = wins["Flat"]
    old = wins["Bound"] & base
    new = wins["Path"] & base
    return dict(gained=int(np.sum(new & ~old)), lost=int(np.sum(old & ~new)),
                retained=int(np.sum(new & old)))


def score(prior,stock,cap,dual,place,out,spec,archive):
    verify(prior,stock,cap,dual,place,out,spec,archive)
    for mode in ("live","replay"):
        for f,h in load(out/(mode+".json"))["files"].items():
            require(digest(out/f)==h,("changed report",f))
    refs = reference(prior)
    panel = load(prior/"panel.json")
    groups = {g:[i for i,p in enumerate(panel) if p["group"]==g] for g in GROUPS}
    groups["first"] = list(examples(panel).values())
    all_wins = {g:[] for g in groups}
    estimates,shape = {},{}
    controls = load(place/"summary.json")["placements"]
    for name,order in orders().items():
        parent = baseline(cap,place,name)
        folder = out/name
        replay = load(folder/"replay.json")
        for f,h in replay["files"].items():
            require(digest(folder/f)==h,(name,f))
        previous,rows = endpoint(parent),endpoint(folder)
        counts = replay["work"]
        require(counts["reads"]<=counts["bound"] and
                counts["query"]["reads"]==replay["bounded"]["trace_scores"],"comparison charges")
        data = estimates[name] = dict(total=counts["reads"],extra=load(folder/"live.json")["extra"])
        for g,keys in groups.items():
            data[g],won = identity(controls[name],keys,panel,previous,rows,refs,order)
            all_wins[g].append(won)
        wins = all_wins["old"][-1]
        data["changes"] = trade(wins)
        target = np.array([panel[i]["support"][0] for i in groups["old"]])[wins["Flat"]]
        shape[name] = {a:measure(f,load(f/"snapshots.json")[-1],order,target,wins[a][wins["Flat"]])
                       for a,f in (("Bound",parent),("Path",folder))}
        print(name, data["old"]["Path"]["kept"],data["changes"],data["total"],flush=True)
    common = {}
    shared = {}
    for g,trial in all_wins.items():
        exact = trial[0]["Flat"]
        common[g] = {}
        for a in ARMS:
            count = np.sum([v[a] for v in trial],axis=0)
            hist = np.bincount(count[exact],minlength=5).tolist()
            common[g][a] = dict(kept=hist[4],union=sum(hist[1:]),hist=hist)
            if g=="old":
                shared[a] = count==4
    gain = paired(panel,groups["old"],seed=642)(shared["Path"].astype(int)-shared["Bound"],shared["Flat"])
    require(common["old"]["Bound"]["kept"]==458,"original intersection")
    passes = all(v["total"]<N*QUERIES and v["old"]["Path"]["kept"]>=522
                 for v in estimates.values()) and common["old"]["Path"]["kept"]>458
    reliable = gain["ci95"][0]>0
    save(out/"geometry.json",shape)
    save(out/"summary.json",dict(placements=estimates,common=common,changes=trade(shared),
                                gain=gain,passed=passes,reliable=reliable,draws=20000,seed=642))
    print("Shared",common["old"]["Path"],gain,"Pass",passes,"reliable",reliable)


if __name__=="__main__":
    score(*map(Path,sys.argv[1:]))
