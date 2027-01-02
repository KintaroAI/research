"""F628. Score unrestricted two-turn replies with interventions on the first."""
from collections import defaultdict

import numpy as np

from .audit import require
from .read_cases import grammar

BASE = ("Text","Empty","TextOpposite")
ALL = (*BASE,"Soft","Reverse","Opposite")
REFERENCES = ("Text","Empty","Reverse","Opposite")


def indicators(rows,arm):
    ok = np.array([r["first"][arm] == r["person"] for r in rows])
    valid = np.array([r["first"][arm] is not None for r in rows])
    raw = np.array([r["pred"][arm] == r["gold"] for r in rows])
    return ok,raw,raw&valid,raw&ok


def measures(rows,arm):
    owner,raw,hit,chain = indicators(rows,arm)
    shaped = hit.reshape(-1,2,2,2,2,2)
    panels = shaped.reshape(-1,32).all(1)
    counts = dict(owner=int(owner.sum()),raw=int(raw.sum()),final=int(hit.sum()),
                  both=int(chain.sum()),panels=int(panels.sum()),
                  both_panels=int(chain.reshape(-1,32).all(1).sum()),
                  reversal_pairs=int(shaped.all(1).sum()),n=len(rows))
    for i,axis in enumerate(("order","verb","role","assignment","display"),1):
        counts[axis] = shaped.sum(tuple(j for j in range(6) if j!=i)).tolist()
    return counts,panels


def paired(rows,panels,arm):
    groups = defaultdict(list)
    for i,r in enumerate(rows[::32]):
        groups[tuple(sorted(grammar(r["event"])))].append(i)
    hit,base = panels["Soft"],panels[arm]
    data = np.array([(len(ix),int(hit[ix].sum())-int(base[ix].sum())) for ix in groups.values()])
    draw = np.random.default_rng(628).integers(0,len(groups),(20000,len(groups)))
    n,delta = data[draw].sum(1).T
    return dict(gained=int((hit&~base).sum()),lost=int((~hit&base).sum()),retained=int((hit&base).sum()),
                ci95_pp=np.quantile(100*delta/n,[.025,.975]).tolist())


def qualify(scores):
    t,e,b = (scores[a] for a in BASE)
    n = t["n"]
    return dict(accuracy=t["final"]>=.85*n,
                groups=min(t["verb"]+t["role"])>=.75*n/2,
                panels=t["panels"]>=n/128,
                swaps=t["reversal_pairs"]>=.7*n/2,
                empty=e["final"]<=n/2 and not e["panels"],
                exchange=t["final"]-b["final"]>=.25*n)


def report(rows,timing):
    scores,panels = {},{}
    for a in rows[0]["pred"]:
        scores[a],panels[a] = measures(rows,a)
    gates = qualify(scores)
    qualified = all(gates.values())
    pairs = {}
    passed = None
    if "Soft" in scores:
        require(qualified,"main control failed")
        pairs = {a:paired(rows,panels,a) for a in REFERENCES}
        passed = (scores["Soft"]["both"]>=.7*len(rows)
                  and 2*pairs["Text"]["retained"]>=scores["Text"]["panels"]
                  and all(pairs[a]["ci95_pp"][0]>0 for a in REFERENCES if a!="Text"))
    return dict(rows=rows,scores=scores,pairs=pairs,gates=gates,qualified=qualified,
                passed=passed,timing=timing)


def fixtures():
    rows = [dict(person="Tim",gold="Rome",first={"X":"Tim"},pred={"X":"Rome"}) for _ in range(32)]
    r = rows[0]
    require(measures(rows,"X")[0]["both_panels"]==1,"intact panel")
    r["first"]["X"] = "Amy"
    s = measures(rows,"X")[0]
    require(s["both_panels"]==0 and s["panels"]==1 and s["owner"]==31,"wrong name")
    r["first"]["X"] = None
    s = measures(rows,"X")[0]
    require(s["panels"]==0 and s["raw"]==32 and s["final"]==31,"first tie")
    r["first"]["X"],r["pred"]["X"] = "Tim",None
    s = measures(rows,"X")[0]
    require(s["panels"]==0 and s["raw"]==31 and s["final"]==31,"second tie")
    return 3
