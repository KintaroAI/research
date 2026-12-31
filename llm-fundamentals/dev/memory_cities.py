"""Independent old records, later locations, and counterfactual scoring for F595."""
from itertools import product
import math
import random

import numpy as np

import memory_boxes as boxes

CITIES="Paris Berlin London Boston Miami Dallas Austin Chicago Denver Toronto Atlanta Houston Seattle".split()
ARMS=("soft","hard","oracle","cosine","position","english","compact","hold_a","hold_b","hold_c")
SPLITS=("pilot","test")
SEED=595


def old_cases(split):
    """Write all possible first two observations before generating locations."""
    assert split in SPLITS
    for s in boxes.scenes(split,seed=SEED):
        for key,words in (("objects",boxes.OBJECTS),("names",boxes.PEOPLE)):
            held={frozenset(p) for p in boxes.partition(words,"train")}
            assert frozenset(s[key]) not in held
        for order,a,b in product(range(2),repeat=3):
            r=dict(s,order_b=order,a=a,b=b)
            left,right=boxes.facts(r,a,b,"inverse")
            yield dict(**r,left=left,right=right)


def entities(r):
    for i in (r["order_a"],1-r["order_a"]):
        yield r["objects"][i^r["a"]],r["names"][i^r["b"]]


def later(split,old):
    rng=random.Random(59500+SPLITS.index(split))
    for scene in range(len(old)//8):
        cities=rng.sample(CITIES,2)
        for ob,oc,q,a,b,c in product(range(2),repeat=6):
            ref=8*scene+4*ob+2*a+b
            r=old[ref]
            assert (r["scene"],r["order_b"],r["a"],r["b"])==(scene,ob,a,b)
            mapping={name:cities[i^c] for i,name in enumerate(r["names"])}
            people=r["names"][::1-2*oc]
            text=" ".join(f"{n} is in {mapping[n]}." for n in people)
            query=r["objects"][q]
            correct=mapping[dict(entities(r))[query]]
            assert cities.index(correct)==q^a^b^c
            yield dict(scene=scene,ref=ref,ob=ob,oc=oc,q=q,a=a,b=b,c=c,query=query,
                       cities=cities,text=text,gold=cities.index(correct),origin=r["order_a"])


def oracle_text(r,style):
    verb=" has the " if style=="english" else ": "
    return "".join(name+verb+obj+".\n" for obj,name in entities(r))


def location(query,hint):
    task="Find the person who has the object, then find their city. " if hint else ""
    return task+f"Where is the {query}? Reply with just the city name."


def verify_order(rows):
    for i,r in enumerate(rows):
        assert [r[k] for k in ("scene","ob","oc","q","a","b","c")]==[i//64]+[i>>k&1 for k in reversed(range(6))]
        assert r["ref"]==i//64*8+4*r["ob"]+2*r["a"]+r["b"]
        for j in (1,2,4,8,3,5,6,16,32):
            assert rows[i^j]["gold"]==r["gold"]^(int(j<16) & (j.bit_count()%2))
        assert rows[i^1]["text"]!=r["text"] and rows[i^2]["text"]==r["text"]


def hits(rows,arm):
    scores=[]
    for r in rows:
        x,y=r["arms"][arm]["logits"]
        assert math.isfinite(x) and math.isfinite(y)
        scores.append((x,y)[r["gold"]]>(x,y)[1-r["gold"]])
    return np.array(scores).reshape(-1,2,2,16)


def scores(rows,arm):
    ok=hits(rows,arm)
    groups=ok.all(-1)
    opp=[r["origin"]!=r["ob"] for r in rows[::16]]
    same=[r["origin"]^r["b"]==r["oc"] for r in rows]
    mask=np.array(same)
    trials=[r["arms"][arm] for r in rows]
    return dict(rows=int(ok.sum()),n=len(rows),groups=int(groups.sum()),scenes=int(groups.all((1,2)).sum()),
                opposite=int(groups.flatten()[opp].sum()),aligned=int(ok.flatten()[mask].sum()),
                unaligned=int(ok.flatten()[~mask].sum()),
                flips=[int((ok & ok[...,np.arange(16)^j]).sum()//2) for j in (4,2,1)],
                unrestricted=sum(y["top"]==r["cities"][r["gold"]] for r,y in zip(rows,trials)),
                positions=sum(y["positions"] for y in trials)/len(rows))


def gains(rows,arm="soft"):
    g={tag:hits(rows,tag).all(-1).mean((1,2)) for tag in ARMS}
    delta={}
    for tag,control in g.items():
        diff=g[arm]-control
        draws=np.random.default_rng(5950).choice(diff,(5000,len(diff))).mean(1)
        delta[tag]=[float(diff.mean()),*np.quantile(draws,(.025,.975)).tolist()]
    return delta


def fixtures():
    rows=list(later("pilot",list(old_cases("pilot"))[:8]))
    verify_order(rows)
    def check(f,correct):
        for r in rows:
            a=f(r)
            r["arms"]={"t":dict(logits=[float(a==j) for j in (0,1)],positions=1,top="")}
        s=scores(rows,"t")
        assert s["rows"]==correct and s["groups"]==4*int(correct==64)
    check(lambda r:r["gold"],64)
    check(lambda r:-1,0)
    check(lambda r:1-r["gold"],0)
    check(lambda r:1,32)
    for j in ("a","b","c"):
        check(lambda r:r["gold"]^r[j],32)
    return 7
