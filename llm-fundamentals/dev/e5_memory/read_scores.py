"""Panel-level decisions and clustered uncertainty for the frozen reader."""
from collections import defaultdict
import numpy as np

from .audit import require
from .read_cases import grammar


def values(rows,task,arm):
    width = 8 if task=="owner" else 32
    hit = np.array([r["pred"][arm]==r["gold"] for r in rows]).reshape(-1,width)
    return hit, hit.all(1)


def measures(rows,task,arm):
    v,ok = values(rows,task,arm)
    p = v.reshape(len(ok),2,2,2,-1)
    distinct = {}
    unique_rows = {}
    for start in range(0,len(rows),v.shape[1]):
        key = tuple(sorted((r["event"],r["suffix"]) for r in rows[start:start+v.shape[1]]))
        distinct.setdefault(key,[]).append(bool(ok[start//v.shape[1]]))
    for r,match in zip(rows,v.flat):
        unique_rows.setdefault((r["event"],r["suffix"]),[]).append(match)
    return dict(rows=int(v.sum()), panels=int(ok.sum()), n=int(v.size),
                role=p.sum((0,1,2,4)).tolist(),verb=p.sum((0,1,3,4)).tolist(),
                reversal_pairs=int(p.all(1).sum()),distinct_panels=len(distinct),
                distinct_complete=sum(all(s) for s in distinct.values()),
                distinct_prompts=len(unique_rows),distinct_rows=sum(all(s) for s in unique_rows.values()))


def gate(rows,task,scores):
    n = len(rows)
    text, empty = scores["Text"],scores["Empty"]
    m = n//(8 if task=="owner" else 32)
    require(empty["rows"]<=n/2 and empty["panels"]==0,"empty shortcut")
    require(all(r["pred"]["ReverseText"]==rows[i^(n//m//2)]["pred"]["Text"]
                for i,r in enumerate(rows)),"wrong event control")
    return (text["rows"]>=.85*n and min(text["role"]+text["verb"])>=.75*n/2
            and text["panels"]>=m/(2 if task=="owner" else 4) and text["reversal_pairs"]>=.7*n/2)


def paired(rows,task,arm,control):
    _,hit = values(rows,task,arm)
    _,base = values(rows,task,control)
    groups = defaultdict(list)
    for i,r in enumerate(rows[::len(rows)//len(hit)]):
        groups[tuple(sorted(grammar(r["event"])))].append(i)
    delta = hit.astype(int)-base.astype(int)
    table = np.array([(len(ids),delta[ids].sum()) for ids in groups.values()])
    samples = np.random.default_rng(627).integers(0,len(groups),(20000,len(groups)))
    counts, diff = table[samples].sum(1).T
    return dict(clusters=len(groups),gained=int((delta==1).sum()),lost=int((delta==-1).sum()),
                retained=int((hit&base).sum()),
                ci95_pp=np.quantile(100*diff/counts,[.025,.975]).tolist())


def report(rows,task,learned):
    scores = {arm:measures(rows,task,arm) for arm in rows[0]["pred"]}
    qualified = gate(rows,task,scores)
    pairs = {}
    passed = None
    if learned:
        pairs = {c:paired(rows,task,"Soft",c) for c in ("Fixed","Unrelated","Text","Nearest","Constant")}
        passed = (qualified and scores["Soft"]["rows"]>=.7*len(rows)
                  and pairs["Text"]["retained"]*2>=scores["Text"]["panels"]
                  and all(pairs[c]["ci95_pp"][0]>0 for c in ("Fixed","Unrelated")))
    return dict(rows=rows,scores=scores,pairs=pairs,qualified=qualified,passed=passed)
