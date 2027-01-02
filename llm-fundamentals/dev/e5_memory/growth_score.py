"""F624. Score only after all prefixes, components and exact answers are replayed."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from .audit import load, log, require, save
from .growth import ARMS, SIZES, work
from .growth_gate import complete


def ancestry(out,arm,n,levels):
    lookup = []
    for h in range(1,len(levels)):
        p = np.load(out/arm/f"meta_{h}.npy")[:levels[h]]
        require(np.all(p[:,3]<=n),"future parent")
        ids = np.full(levels[h-1],-1,dtype=np.int64)
        ids[p[:,:2]] = np.arange(len(p))[:,None]
        lookup.append(ids)
    return lookup


def first_loss(address,parents,selected):
    branch = [address]
    for level in parents:
        idx = int(level[branch[-1]])
        if idx<0:
            break
        branch.append(idx)
    for h in reversed(range(len(branch))):
        if branch[h] not in selected[h]:
            return h
    return -1


def intervals(panel,keys,success):
    """Paired whole-article resamples, keeping denominators in each draw."""
    ids = [panel[i]["article"] for i in keys]
    articles = sorted(set(ids))
    require(len(articles)==43,"article groups")
    by = np.array([articles.index(a) for a in ids])
    rng = np.random.default_rng(624)
    frequency = rng.multinomial(len(articles), np.full(len(articles),1/len(articles)),20000)
    flat = success["Flat"]
    def ci(delta,mask):
        counts = np.bincount(by,weights=mask)
        pooled = np.bincount(by,weights=mask*delta)
        hit = frequency@counts
        require(np.min(hit)>0,"zero denominator")
        est = (frequency@pooled)/hit
        return dict(point=float(pooled.sum()/counts.sum()),ci95=np.quantile(est,[.025,.975]).tolist())
    out = {a:ci(success[a],flat) for a in ARMS}
    delta = success["Near"].astype(int)-success["Time"].astype(int)
    out["delta_retained"] = ci(delta,flat)
    out["delta_all"] = ci(delta,np.ones(len(by)))
    return out


def group(panel,keys,rows,parents):
    success = {}
    report = dict(queries=len(keys))
    target = [panel[k]["support"] for k in keys]
    for a in ("Flat",*ARMS):
        entries = [rows[k][a] for k in keys]
        all4 = np.array([complete(v["ranking"],t) for t,v in zip(target,entries)])
        any4 = sum(bool(set(t).intersection(v["ranking"])) for t,v in zip(target,entries))
        success[a] = all4
        base = success["Flat"]
        paired = dict(kept=int(sum(base & all4)),gained=int(sum(~base & all4)),lost=int(sum(base & ~all4)))
        hits = {s for t,b in zip(target,all4) if b for s in t}
        report[a] = dict(all=int(sum(all4)),any=any4,distinct=len(hits),**paired)
        if a=="Flat":
            continue
        cuts,missed = Counter(),Counter()
        for t,r,ok,hit in zip(target,entries,all4,base):
            h = max(first_loss(s,parents[a],r["selected"]) for s in t)
            require((h==-1)==bool(ok),"mismatched ancestry")
            if not ok:
                missed[h] += 1
                if hit:
                    cuts[h] += 1
        require(cuts[0]==0 and sum(cuts.values())==paired["lost"],"missing flat hits at ranking")
        report[a].update(first_loss=dict(cuts),first_miss=dict(missed))
    if panel[keys[0]]["group"]=="old":
        report["bootstrap"] = intervals(panel,keys,success)
    return report


def run(out):
    panel = load(out/"panel.json")
    replay = load(out/"replay.json")
    require(replay["queries"]==6296 and all(replay["checks"].values()),"incomplete audit")
    rows = {n:{} for n in SIZES}
    for r in log(out/"results.jsonl"):
        rows[r["n"]][r["i"]] = r
    stats = {a:np.load(out/f"{a}_inserts.npy") for a in ARMS}
    report = {}
    costs = load(out/"cost.json")
    require([c["n"] for c in costs]==list(SIZES),"missing scale")
    for n,bill in zip(SIZES,costs):
        parents = {}
        summary = dict(timing={})
        for a in ARMS:
            counts = work(n,a=="Near")
            require(replay[a]["prefixes"][str(n)]["reads"]==counts["reads"]==bill[a]["reads"],
                    "logged work")
            if n==SIZES[-1]:
                require(replay[a]["node_bytes"]==bill[a]["bytes"] and
                        replay[a]["neighbor_comparisons"]==bill[a]["comparisons"],"node bill")
            times,joins,comparisons = stats[a][:n].T
            require(all(times>0) and sum(joins)==counts["merges"] and
                    np.array_equal(comparisons,joins*(31 if a=="Near" else 0)),"updates")
            parents[a] = ancestry(out,a,n,counts["levels"])
        for a in ("Flat",*ARMS):
            ms = [r[a]["ms"] for r in rows[n].values()]
            summary["timing"][a] = dict(p50_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)))
        for name in ("old","two","three","four","newer"):
            keys = [i for i in rows[n] if panel[i]["group"]==name]
            if keys:
                summary[name] = group(panel,keys,rows[n],parents)
        report[str(n)] = summary
        old = summary["old"]
        print(n, "flat",old["Flat"]["all"], "distinct",old["Flat"]["distinct"],
              [(a,old[a]["all"],old[a]["kept"]) for a in ARMS],flush=True)
    final = report[str(SIZES[-1])]["old"]
    ok = final["Flat"]["distinct"]>=100
    result = dict(qualified=ok,near_advantage=ok and final["bootstrap"]["delta_retained"]["ci95"][0]>0)
    for a in ARMS:
        result[a] = ok and final[a]["kept"]>=.90*final["Flat"]["all"] and costs[-1][a]["reads"]<SIZES[-1]/2
    save(out/"summary.json",dict(decision=result,scales=report,draws=20000,seed=624))
    print(result)


if __name__=="__main__":
    run(Path(sys.argv[1]))
