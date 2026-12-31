"""F600. Change the number of alternatives and force the two orders to disagree."""
from itertools import product
import random

import memory_boxes as boxes
from memory_covariance import ORIGINAL, WORDS

WIDTHS = (2,3,4,8)


def panels(k, fresh, pilot):
    seed = (1600 if fresh else 600)+k+(10000 if pilot else 0)
    rng = random.Random(seed)
    split = "pilot" if pilot else "test"
    vocab = WORDS if fresh else ORIGINAL

    def take(j):
        if k>2 or j==2:
            return rng.sample(vocab[j],k)
        pair = rng.choice(boxes.partition(ORIGINAL[j],split))
        return [vocab[j][ORIGINAL[j].index(w)] for w in rng.sample(pair,2)]

    used = set()
    for p in range(16 if pilot else 128):
        while True:
            objects,names,colors = [take(j) for j in range(3)]
            key = tuple(tuple(sorted(items)) for items in (objects,names,colors))
            if key not in used:
                used.add(key)
                break
        left = rng.sample(range(k),k)
        right = left
        while any(u==v for u,v in zip(left,right)):
            right = rng.sample(range(k),k)
        for a,b,q in product(range(2),range(2),range(k)):
            yield dict(panel=p,a=a,b=b,q=q,objects=objects,names=names,colors=colors,
                       order_a=left,order_b=right,query=objects[q],arms={})


def reference(r):
    k = len(r["colors"])
    x = [[r["colors"][i],r["objects"][(i+r["a"])%k]] for i in r["order_a"]]
    y = [[r["colors"][i],r["names"][(i+r["b"])%k]] for i in r["order_b"]]
    return x,y


def records(r):
    x,y = reference(r)
    return (" ".join(f"The {item} lies in the {color} box." for color,item in x),
            " ".join(f"The {color} box is with {name}." for color,name in y))


def compact(pairs):
    return " ".join(f"{color}: {name}." for color,name in pairs)+"\n"


def truth(r):
    k = len(r["colors"])
    color = (r["q"]-r["a"])%k
    owner = r["names"][(color+r["b"])%k]
    return r["order_a"].index(color),r["order_b"].index(color),owner


def lookup(query,x,y):
    paths = [i for i,(_,item) in enumerate(x) if item==query]
    if len(paths)!=1:
        return None,None
    p, = paths
    answers = [owner for color,owner in y if color==x[p][0]]
    return answers[0] if len(answers)==1 else None,y[p][1]


def winner(values):
    peak = max(values)
    return values.index(peak) if values.count(peak)==1 else None


def evaluate(rows,k):
    import numpy as np
    scores,panels = {},{}
    for arm in rows[0]["arms"]:
        choices = [r["arms"][arm] for r in rows]
        goals = [truth(r) for r in rows]
        ok = np.array([d["answer"]==g[2] for d,g in zip(choices,goals,strict=True)])
        blocks = ok.reshape(-1,4*k)
        panels[arm] = blocks.mean(1)
        s = scores[arm] = dict(n=len(rows),answers=int(ok.sum()),groups=int(blocks.all(1).sum()))
        if "p" in choices[0]:
            for field,key,j in (("first","p",0),("second","r",1),("final","y",1)):
                picks = [winner(c[key]) for c in choices]
                s[field] = sum(x==g[j] for x,g in zip(picks,goals,strict=True))
                s[field+"_ties"] = picks.count(None)
            s["margin"] = float(np.mean([c["y"][g[1]]-max(y for j,y in enumerate(c["y"]) if j!=g[1])
                                         for c,g in zip(choices,goals,strict=True)]))
    panels["shuffled"] = np.mean([panels[f"shuffle{seed}"] for seed in (599,600,601)],axis=0)
    gains = {}
    for key in ("zero","initial_positive","shuffled","teacher","fixed","soft_positive"):
        diff = panels["positive"]-panels[key]
        draws = np.random.default_rng(6000).choice(diff,(5000,len(diff))).mean(1)
        gains[key] = [float(diff.mean()), *np.quantile(draws,(.025,.975)).tolist()]
    return dict(scores=scores,gains=gains)
