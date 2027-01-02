"""F631. Compare ANN and annotated recall separately on identical query IDs."""
from pathlib import Path
import sys

import numpy as np

from .audit import load, log, require, save
from .graph_gate import GROUPS, WIDTHS, available, reference
from .growth import SIZES
from .growth_gate import complete
from .model import digest


def paired(panel,keys,draws=20000,seed=624):
    """Ratio intervals using common draws of 43 source articles for all methods."""
    articles,by = np.unique([panel[i]["article"] for i in keys],return_inverse=True)
    k = len(articles)
    counts = np.random.default_rng(seed).multinomial(k,np.full(k,1/k),draws)

    def interval(delta,mask=None):
        mask = np.ones(len(by)) if mask is None else mask
        base = np.bincount(by,weights=mask,minlength=k)
        gain = np.bincount(by,weights=mask*np.asarray(delta,dtype=float),minlength=k)
        n = counts@base
        require(np.min(n)>0,"empty resample")
        return dict(point=float(gain.sum()/base.sum()),
                    ci95=np.quantile((counts@gain)/n,[.025,.975]).tolist(),articles=k)
    return interval


def evaluate(panel,keys,rankings):
    support = [panel[i]["support"] for i in keys]
    result = {"queries":len(keys)}
    success = {}
    flat = rankings["Flat"]
    for a,r in rankings.items():
        require(len(keys)==len(r) and all(len(ids)==4 for ids in r),"misalignment")
        ok = np.array([complete(u,t) for u,t in zip(r,support)])
        success[a] = ok
        exact = success["Flat"]
        result[a] = dict(
            all=int(ok.sum()),any=sum(bool(set(t)&set(u)) for t,u in zip(support,r)),
            kept=int((exact&ok).sum()), gained=int((~exact&ok).sum()),lost=int((exact&~ok).sum()),
            overlap=sum(len(set(b)&set(u)) for b,u in zip(flat,r)),
            same_set=sum(set(b)==set(u) for b,u in zip(flat,r)),
            same_order=sum(b==u for b,u in zip(flat,r)),
            same_first=sum(u[0]==b[0] for b,u in zip(flat,r)),
            distinct=len({i for t,h in zip(support,ok) if h for i in t}))
    return result,success


def group(panel,keys,rows,arms):
    ranks = {a:[rows[i][a]["ranking"] for i in keys] for a in arms}
    result,success = evaluate(panel,keys,ranks)
    if panel[keys[0]]["group"]=="old":
        interval = paired(panel,keys)
        flat = success["Flat"]
        for a,y in success.items():
            result[a]["retention"] = interval(y,flat)
            result[a]["vs_flat"] = interval(y.astype(int)-flat)
            result[a]["vs_time"] = interval(y.astype(int)-success["Time"],flat)
            result[a]["vs_near"] = interval(y.astype(int)-success["Near"],flat)
    if "Native" in arms:
        for a in arms:
            result[a]["native_overlap"] = sum(len(set(b)&set(u))
                                               for b,u in zip(ranks["Native"],ranks[a]))
            result[a]["native_kept"] = int((success[a]&success["Native"]).sum())
    return result


def distribution(v):
    v = np.asarray(v)
    return dict(total=int(v.sum()),mean=float(v.mean()),p50=float(np.median(v)),
                p95=float(np.percentile(v,95)),max=int(np.max(v)))


def timed(reads,ns):
    return dict(**distribution(reads),ns=distribution(ns))


def score(prior,out):
    replay = load(out/"replay.json")
    require((replay["queries"],replay["checks"])==(6296,25184) and all(
        digest(out/p)==s for p,s in replay["files"].items()), "unverified replay")
    rows = reference(prior)
    panel = load(prior/"panel.json")
    stats = np.load(out/"inserts.npy")
    graphs = [f"H{ef}" for ef in WIDTHS]
    for r in log(out/"results.jsonl"):
        rows[r["n"],r["i"]].update({a:r[a] for a in graphs})
    for r in log(out/"native.jsonl"):
        rows[r["n"],r["i"]]["Native"] = r
    costs = load(prior/"cost.json")
    scales = {}
    paid = {a:0 for a in ("Flat","Time","Near",*graphs)}
    starts = 0
    for size,n in enumerate(SIZES):
        data = [rows[n,i] for i in range(available(n))]
        bill = costs[size]
        require(bill["n"]==n,"tree bill")
        arms = ["Flat","Time","Near",*graphs]
        if n==SIZES[-1]:
            arms.append("Native")
        cost = dict(writes=timed(*stats[:n].T),increment=timed(*stats[starts:n].T))
        starts = n
        cost["build"] = dict(Flat=0,Time=0,Near=bill["Near"]["comparisons"],
                             HNSW=cost["writes"]["total"])
        for a in arms:
            times = [r[a]["ns"] if "ns" in r[a] else round(1e6*r[a]["ms"]) for r in data]
            cost[a] = timed([r[a]["reads"] for r in data],times)
            if a=="Native":
                continue
            build = cost["build"]["HNSW" if a in graphs else a]
            paid[a] += cost[a]["total"]
            cost[a].update(cumulative_queries=paid[a],cumulative_total=build+paid[a],
                           read_per_write=build+n*cost[a]["mean"],
                           at_tree_cost=sum(r[a]["reads"]<=bill["Time"]["reads"] for r in data))
        scale = dict(cost=cost)
        for g in GROUPS:
            keys = [i for i in range(len(data)) if panel[i]["group"]==g]
            if keys:
                scale[g] = group(panel,keys,data,arms)
                for a in graphs:
                    scale[g][a]["comparisons"] = distribution([data[i][a]["reads"] for i in keys])
        scales[str(n)] = scale
        print(n,"exact",scale["old"]["Flat"]["all"],"kept / mean reads",
              [(a,scale["old"][a]["kept"],round(cost[a]["mean"],2)) for a in graphs])
    end = scales[str(SIZES[-1])]
    require(end["old"]["Flat"]["all"]==580 and end["cost"]["Time"]["mean"]==1010,
            "changed primary comparison")
    mean = end["cost"]["H32"]["mean"]
    passed = end["old"]["H32"]["kept"]>=522 and mean<SIZES[-1]/2
    decision = dict(primary=passed,within_tree=mean<=1010)
    save(out/"summary.json",dict(scales=scales,decision=decision,seed=624,draws=20000))
    print(decision)


if __name__=="__main__":
    score(*map(Path,sys.argv[1:]))
