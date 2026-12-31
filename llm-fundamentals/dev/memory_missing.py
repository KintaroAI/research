"""F601. Generate six interventions, count plausible links and score complete panels."""
from itertools import groupby
import random

import numpy as np

from memory_covariance import WORDS,ORIGINAL

KINDS = ("unique","irrelevant","missing_a","multiple_a","missing_b","multiple_b")
METHODS = ("original","spaced","mean")
WIDTH = 6


def exact(query,x,y):
    first = [c for c,obj in x if obj==query]
    if len(first)!=1:
        return "multiple_a" if first else "missing_a"
    second = [name for c,name in y if c==first[0]]
    if len(second)!=1:
        return "multiple_b" if second else "missing_b"
    return second[0]


def cases(fresh,pilot):
    rng = random.Random((1601 if fresh else 601)+(10000 if pilot else 0))
    for panel in range(32 if pilot else 256):
        obj,names,colors = [rng.sample(words,7) for words in (WORDS if fresh else ORIGINAL)]
        a = rng.sample(range(WIDTH),WIDTH)
        b = a
        while any(i==j for i,j in zip(a,b)):
            b = rng.sample(range(WIDTH),WIDTH)
        q,i,j = rng.sample(range(WIDTH),3)
        for kind in KINDS:
            x = [[colors[t],obj[t]] for t in range(WIDTH)]
            y = [[colors[t],names[t]] for t in range(WIDTH)]
            if kind=="irrelevant":
                x[i][1] = obj[j]
                y[j][0] = colors[i]
            elif kind=="missing_a":
                x[q][1] = obj[6]
            elif kind=="multiple_a":
                x[i][1] = obj[q]
            elif kind=="missing_b":
                y[q][0] = colors[6]
            elif kind=="multiple_b":
                y[i][0] = colors[q]
            yield dict(panel=panel,kind=kind,query=obj[q],x=[x[t] for t in a],y=[y[t] for t in b],
                       gold=names[q] if kind in KINDS[:2] else kind,raw={},answers={})


def reference(rows):
    sizes = []
    for kind in KINDS:
        sizes.append(sum(r["kind"]==kind for r in rows))
    for r in rows:
        assert exact(r["query"],r["x"],r["y"])==r["gold"]
        if r["kind"] in KINDS[:2]:
            i, = [j for j,p in enumerate(r["x"]) if p[1]==r["query"]]
            assert r["y"][i][1]!=r["gold"]
    return min(sizes)


def count(values,t):
    return min(2,sum(x>=t for x in values))


def decision(raw,thresholds):
    for stage,t in zip("ab",thresholds,strict=True):
        n = count(raw[stage],t)
        if n!=1:
            return ("missing_" if not n else "multiple_")+stage
    return raw["names"][raw["b"].index(max(raw["b"]))]


def fit_threshold(rows,method,step):
    relevant = [r for r in rows if step=="a" or r["kind"] not in KINDS[2:4]]
    target = np.array([0 if r["kind"]=="missing_"+step else
                       2 if r["kind"]=="multiple_"+step else 1 for r in relevant])
    matrix = np.array([r["raw"][method][step] for r in relevant])
    grid = np.arange(-100,201)/100
    scores = (matrix[:,:,None]>=grid).sum(1).clip(max=2)
    rates = [(scores[target==group]==group).mean(0) for group in range(3)]
    quality = list(zip(np.min(rates,0),np.mean(rates,0)))
    best = max(quality)
    runs = [list(items) for valid,items in groupby(range(len(grid)),lambda k:quality[k]==best) if valid]
    selected = max(runs,key=len)
    return float(grid[(selected[0]+selected[-1])//2])


def classify(rows,thresholds):
    for r in rows:
        result = r["answers"]
        result["literal"] = exact(r["query"],r["x"],r["y"])
        result["peaks"] = exact(r["query"],r["u"],r["v"])
        result["refuse"] = "abstain"
        for method,raw in r["raw"].items():
            result[method] = decision(raw,thresholds[method])
            result[method+"_forced"] = raw["names"][raw["b"].index(max(raw["b"]))]


def score(rows):
    scores,flags = {},{}
    for arm in rows[0]["answers"]:
        predictions = [r["answers"][arm] for r in rows]
        ok = np.array([r["gold"]==s for r,s in zip(rows,predictions,strict=True)]).reshape(-1,6)
        emitted = np.array([s not in (*KINDS[2:],"abstain") for s in predictions]).reshape(-1,6)
        flags[arm] = ok.all(1).astype(float)
        scores[arm] = dict(correct=ok.sum(0).tolist(),emitted=emitted.sum(0).tolist(),
                           complete=int(flags[arm].sum()),coarse=int(ok[:,:2].sum()+(~emitted[:,2:]).sum()))
    gains = {}
    for arm,value in flags.items():
        diff = flags["original"]-value
        sims = np.random.default_rng(6010).choice(diff,(5000,len(diff))).mean(1)
        gains[arm] = [float(diff.mean()),*np.quantile(sims,(.025,.975)).tolist()]
    return dict(scores=scores,gains=gains)


def fixtures():
    ex = dict(a=[.8,.9],b=[.6,.4],names=["Bob","Tom"])
    assert decision(ex,[.5,.5])=="multiple_a"
    assert decision(ex,[.95,.5])=="missing_a"
    assert decision(ex,[.85,.5])=="Bob"
    assert decision(ex,[.85,.4])=="multiple_b"
    assert decision(ex,[.85,.7])=="missing_b"
    assert decision(dict(ex,a=[.9,.9]),[.9,.5])=="multiple_a"
    data = list(cases(False,True))
    reference(data)
    t = data[0]
    assert exact(t["query"],t["x"],[[x[0],y[1]] for x,y in zip(t["y"],t["y"][1:]+t["y"][:1])])!=t["gold"]
    return 7
