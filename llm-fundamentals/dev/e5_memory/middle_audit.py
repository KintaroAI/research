"""F622. Recount support from the public rankings and trace changes in the F621 cohorts.

The A-best flag concerns the best passage A visited in each required session.
It is neither the session's full-archive maximum nor a relevance label on text.
Stage arrays follow the order of search (octets, quartets, pairs).
"""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from memory_eval.schema import positions
from .audit import load, log, require, save


ARMS = ("A", "H", "P")
STAGES = ("top", "middle", "visited")
READS = ("top_reads", "middle_reads", "bottom_reads", "leaf_reads")
PREFIXES = {"survive":"", "best":"best_", "best_H":"best_H_", "full":"full_"}
SIZES = {"1":170, "2":229, "3":39, "4":18, "over":14}


def check_entry(item, counts):
    """Check the changed decision's boundary even on requests without support."""
    key, common, records = item["case"], item["common"], item["arms"]
    needed, at = common["support"], common["at"]
    positions(needed, at, at)
    require(set(records)==set(ARMS) and common["over_budget"]==(len(needed)>4), key)
    traces = {a:r["trace"] for a,r in records.items()}
    for field in ("n_windows", "top_groups", *(p+"top" for p in PREFIXES.values())):
        require(traces["A"][field]==traces["H"][field]==traces["P"][field], (key,field))
    for field in ("middle_groups", *(p+"middle" for p in PREFIXES.values())):
        require(traces["P"][field]==traces["H"][field], (key,field))
    result = {}
    for a,record in records.items():
        rank, t, bill = record["ranking"], traces[a], counts[a]
        positions(rank, at, 4)
        n = t["n_windows"]
        top, middle, leaves = map(set, (t["top_groups"],t["middle_groups"],t["windows"]))
        # Count partial nodes with their actual number of children.
        quartets = {j for i in top for j in (2*i,2*i+1) if 4*j<n}
        pairs = sum(1 for i in middle for j in (2*i,2*i+1) if 2*j<n)
        require(n>=at and top <= set(range((n+7)//8))
                and len(top)==len(t["top_groups"])==min((n+7)//8,32)
                and middle <= quartets and len(middle)==len(t["middle_groups"])==min(len(quartets),16)
                and leaves <= set(range(n)) and len(leaves)==record["candidates"]==len(t["windows"])
                and tuple(t[k] for k in READS)==((n+7)//8,len(quartets),pairs,len(leaves))
                and sum(t[k] for k in READS)==record["reads"], (key,a,"selection bill"))
        bill["reads"] += record["reads"]
        bill["underfilled"] += int(len(rank)<4)
        for k in READS:
            bill[k] += t[k]
        require(set(rank)<=set(t["visited"]) and len(rank)==min(4,len(t["visited"])),
                (key,a,"returned sources"))
        if not needed:
            require(record["scores"]=={"empty":int(not rank)}, (key,a,"unsupported"))
            bill["empty_on_missing"] += int(not rank)
            continue
        gold = set(needed)
        found = dict(first=bool(rank and rank[0] in gold), any=bool(gold.intersection(rank)),
                     all=gold.issubset(rank))
        for k,v in found.items():
            require(record["scores"][k]==v, (key,a,k))
            bill[k] += v
        bill["single" if len(gold)==1 else "multi"] += found["all"]
        r = result[a] = dict(win=found["all"],ranking=rank)
        for label,prefix in PREFIXES.items():
            sets = [set(t[prefix+s]) for s in STAGES]
            require(sets[0]>=sets[1]>=sets[2] and
                    all(ids<=set(t[s]) for ids,s in zip(sets,STAGES)), (key,a,label))
            r[label] = [gold<=ids for ids in sets]
        if a in ("A","H"):
            own = "best" if a=="A" else "best_H"
            require(r[own]==[r["survive"][-1]]*3, (key,a,"reference best"))
    if needed:
        return dict(case=key,support=needed,arms=result)


def size(row):
    n = len(row["support"])
    return str(n) if n<=4 else "over"


def totals(rows, a):
    items = [e["arms"][a] for e in rows]
    result = {label:[sum(r[label][i] for r in items) for i in range(3)] for label in PREFIXES}
    result["wins"] = sum(r["win"] for r in items)
    remaining = [len(rows),*result["survive"],result["wins"]]
    result["first_loss"] = [x-y for x,y in zip(remaining,remaining[1:])]
    return result


def cohort(rows):
    return dict(n=len(rows), by_support=dict(Counter(map(size,rows))),
                arms={a:totals(rows,a) for a in ARMS})


def changed(rows, ref, a):
    return [e for e in rows if e["arms"][ref]["win"] and not e["arms"][a]["win"]]


def compare(rows, ref, a, reported):
    lost, gained = changed(rows,ref,a), changed(rows,a,ref)
    l,g = len(lost),len(gained)
    before = sum(e["arms"][ref]["win"] for e in rows)
    expected = dict(n=len(rows),baseline=before,candidate=before+g-l,retained=before-l,
                    lost=l,gained=g,net=g-l)
    loss = totals(lost,a)["first_loss"]
    expected.update(zip(("lost_top","lost_middle","lost_bottom","lost_at_rank"),loss))
    require(all(reported[k]==v for k,v in expected.items()), (ref,a,"paired counts"))
    return expected


def audit(rows, counts, primary):
    require(Counter(map(size,rows))==SIZES and len(rows)==primary["n"]==470
            and primary["missing"]==30 and primary["over_budget"]==14
            and primary["queries"]==500, "eligibility")
    for a in ARMS:
        r = primary["arms"][a]
        require(all(r[k]==v for k,v in counts[a].items()), (a,"totals"))
        overall = totals(rows,a)
        for label,prefix in (("survive",""),("full","full_"),("best","best_A_"),("best_H","best_H_")):
            require(overall[label]==[r["survival"][prefix+s] for s in STAGES], (a,label))
        for ref in ("A","H"):
            pair = r["vs"][ref]
            delta = compare(rows,ref,a,pair)
            n,g,l = len(rows),delta["gained"],delta["lost"]
            draws = np.random.default_rng(617).multinomial(n,[g/n,l/n,(n-g-l)/n],20000)
            ci = np.percentile(draws[:,0]-draws[:,1],[2.5,97.5])
            require(np.allclose(ci,pair["net_ci95"],rtol=0,atol=1e-10), (ref,a,"interval"))
    for a,expected in (("A",(388,454,159,229,119168)),("H",(383,454,158,225,119141))):
        require(tuple(counts[a][k] for k in ("all","any","single","multi","reads"))==expected,
                (a,"F621 control"))

    old_loss,old_gain = changed(rows,"A","H"),changed(rows,"H","A")
    pair_loss = [e for e in old_loss if e["arms"]["H"]["best"][1:]==[True,False]]
    both = [e for e in rows if all(e["arms"][a]["win"] for a in ("A","H"))]
    neither = [e for e in rows if not any(e["arms"][a]["win"] for a in ("A","H"))]
    require(tuple(map(len,(old_loss,old_gain,pair_loss,both,neither)))==(10,5,7,378,77)
            and totals(old_loss,"H")["best"]==[10,8,1]
            and totals(old_loss,"H")["survive"]==[10,10,6], "F621 subsets")
    groups = dict(old_loss=old_loss,old_gain=old_gain,pair_loss=pair_loss,
                  both=both,neither=neither,new_loss=changed(both,"A","P"),
                  new_gain=changed(neither,"P","A"))
    groups.update({"loss_vs_"+a:changed(rows,a,"P") for a in ("A","H")})
    groups.update({"gain_vs_"+a:changed(rows,"P",a) for a in ("A","H")})
    require(len(groups["gain_vs_H"])==totals(old_loss,"P")["wins"]+len(groups["new_gain"]),
            "gain partition")
    require(len(groups["loss_vs_H"])==5-totals(old_gain,"P")["wins"]+len(groups["new_loss"]),
            "loss partition")
    sizes = {}
    for s in SIZES:
        subset = [r for r in rows if size(r)==s]
        stats = primary["arms"]["P"]["by_support"][s]
        sizes[s] = {ref:compare(subset,ref,"P",stats[ref]) for ref in ("A","H")}
    return dict(counts=counts,by_support=sizes,cohorts={k:cohort(v) for k,v in groups.items()})


def run(out):
    primary = load(out/"open.json")["primary"]
    seen, rows = set(), []
    counts = {a:Counter() for a in ARMS}
    for entry in log(out/"open/public.jsonl"):
        if entry["dataset"]!="longmemeval":
            continue
        require(entry["case"] not in seen, ("duplicate",entry["case"]))
        seen.add(entry["case"])
        item = check_entry(entry,counts)
        if item is not None:
            rows.append(item)
    require(len(seen)==500, "LongMemEval coverage")
    report = audit(rows,counts,primary)
    for key,group in report["cohorts"].items():
        print(key,group["n"],"P wins",group["arms"]["P"]["wins"])
    for row in rows:
        for arm in row["arms"].values():
            del arm["best_H"],arm["full"]
    save(out/"changes.json",rows)
    save(out/"audit.json",report)


if __name__=="__main__":
    if len(sys.argv)!=2:
        sys.exit("usage: python -m e5_memory.middle_audit OUT")
    run(Path(sys.argv[1]))
