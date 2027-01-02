"""Qualification and drift checks for F623."""
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

from .audit import load, log, require, save
from .budget import BudgetHistory, WIDTHS, builders, parity
from .flat import cache, dot, rank
from .middle import prior
from .model import digest
from .routing import search
from .trial_open import evaluate
from .verify_flat import cases
from .verify_route import means, descend, READS

ARCHIVE = {
    "open/local.jsonl": "69b59971f425f52c9a89a61f8c1e559e69d7d62245fa181bcac9db813bd7125e",
    "open/public.jsonl": "7c06f72f423e2cb59d1e34f003bee9b7649e74f2468267fc2faf1ef5e1176813",
    "open/copy.jsonl": "059318ecde66c4d8c55365b96fc9b87721ff40051b5e45a6b76943da984365ef",
    "open/fixed.jsonl": "a367a1d2cc6e3c055ba45279fc4827111e0cc5bcb1517838409c6a851335528d",
    "open.json": "25b15bc323050d1461a7a6d7d6ad82f7bb02f71d1e18e998e28ac9649a603a1d",
}
EARLY = {"00ca467f","gpt4_372c3eed","d905b33f","73d42213","gpt4_68e94287","b46e15ee"}
SHORT = {
    "index.json": "80c3c7d730b1f2da81c4213c40e50e61e8d68b8b4b0dda8b4b48e49959966a00",
    "tokens.npy": "b6c3607c9c196e9dfec268dcb27117aacc23ebed2c3aab6693049e37a157c1fc",
    "vectors.npy": "1517677fc3a99aacedacf0f4b40b9a1f8f811013a66a75a33bfdda20512268e4",
}


def frozen():
    require(all(digest(prior()/p) == h for p,h in ARCHIVE.items()), "F622 drift")
    folder = Path(os.environ["E5_CACHE"])
    meta = load(folder/"meta.json")
    require(meta["files"]==SHORT and (meta["width"],meta["overlap"])==(120,8), "F615 drift")
    return cache(str(folder))


def boundary(arm):
    """Degrade just the target parent's score to put it one place below the cutoff."""
    n = 320
    x = np.eye(n,768,dtype=np.float32)
    ids = np.arange(n)
    first = [ids[::w] for w in (2,4,8)]
    target = 256 if arm=="Early" else 16
    stack = means(x)
    score = 2 if arm=="Early" else 0
    stack[score][target//(2 << score)] = x[-1]
    for name, widths in WIDTHS.items():
        r = search(x,ids,ids+1,stack,first,x[target],4,1,widths=widths)
        require((target+1 in r["ranking"]) == (name==arm) and
                r["reads"] == 40+2*sum(widths), ("width sensitivity",name,arm,r))


def tied(n):
    x = np.zeros((n,768), dtype=np.float32)
    x[:,0] = 1
    ids = np.arange(n)
    order = ids[::-1]
    stack = means(x[order])
    first = [np.minimum.reduceat(order,ids[::w]) for w in (2,4,8)]
    for arm, widths in WIDTHS.items():
        r = search(x,order,ids+1,stack,first,x[0],4,1,widths=widths)
        _, t = descend(order.tolist(),stack,x[0],1,widths)
        require(r["ranking"]==list(range(1,min(4,n)+1)) and
                r["reads"]==sum(t[k] for k in READS) and r["candidates"]==t["leaf_reads"],
                ("tied prefix",arm,n))


def qualify(sources, out, spec):
    out.mkdir(exist_ok=True, parents=True)
    require(not (out/"qualification.json").exists(), "new destination required")
    obs = []
    def record(metric, group, count):
        obs.append(dict(metric=metric, group=group, count=count, value=1))
        print(metric,group,count,flush=True)

    bank = frozen()
    record("pinned","short",len(SHORT))
    record("pinned","F622",len(ARCHIVE))
    rows = {r["case"]:r for r in log(prior()/"open/public.jsonl") if r["dataset"]=="longmemeval"}
    counts, late = Counter(), set()
    for k,row in rows.items():
        gold = set(row["common"]["support"])
        counts["one" if len(gold)==1 else "many" if gold else "absent"] += 1
        counts["over"] += int(len(gold)>4)
        a = row["arms"]["A"]
        if gold<=set(a["trace"]["middle"]) and not gold<=set(a["trace"]["visited"]):
            late.add(k)
    require(counts==dict(one=170,many=300,over=14,absent=30) and len(rows)==500, "coverage")
    for k,n in counts.items():
        record("cases",k,n)
    require(len(late)==46 and all(rows[i]["arms"]["A"]["scores"]["all"]==0 for i in EARLY),
            "F618 and F622 cases")
    for name, group in (("early",EARLY),("late",late)):
        record("target",name,len(group))
        boundary(name.title())
        record("positive",name,1)
    ns = [1,2,3,4,7,8,15,16,17,31,32,33,63,64,65,255,*range(256,264),*range(317,325)]
    for n in ns:
        tied(n)
    for a in WIDTHS:
        record("tied",a,len(ns))

    chosen = {next(i for i,r in rows.items() if r["arms"]["A"]["trace"]["n_windows"]%8==j
                   and r["arms"]["A"]["scores"]["all"]) for j in (0,1,4,7)}
    done = set()
    for ds,scale,case in cases("public",sources):
        if ds!="longmemeval" or case.id not in chosen:
            continue
        q, = case.queries
        h = BudgetHistory(bank,builders())
        h.advance(case.records,q.at,0)
        common,answers,traces = evaluate(h,q,case.records,0,False,True)
        cue, = bank.get(q.text,True)
        ids = np.arange(len(h.keys))
        wanted = rank(ids,dot(h.keys,cue),h.owners,4)
        for a,stack in h.stacks.items():
            answers[a]["trace"] = traces[a]
            full = search(h.keys,h.order,h.owners,stack,h.first,cue,4,1,True,WIDTHS[a])
            require(full["ranking"]==wanted and full["candidates"]==len(ids), "exhaustive")
        parity(dict(dataset=ds,scale=scale,case=case.id,index=1,common=common,arms=answers),rows[case.id])
        done.add(case.id)
        if done==chosen:
            break
    require(chosen==done and len(done)==4, "pilot")
    for a in WIDTHS:
        record("exhaustive",a,len(done))
    record("parity","A",len(done))
    record("parity","singleton",sum("singleton" in rows[k]["arms"]["A"]["trace"] for k in done))
    record("fixed","prefix",len(done))
    save(out/"qualification.json",dict(spec_sha256=digest(spec),observations=obs,
         pilot=sorted(done),early=sorted(EARLY),late=sorted(late)))


def verify(out,spec):
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(root))
    from research_lab.preflight import Requirement, assess
    doc,evidence = load(spec),load(out/"qualification.json")
    require(evidence["spec_sha256"]==digest(spec) and doc["plan_sha256"]==digest(root/doc["plan"]),
            "setup drift")
    frozen()
    tests = [Requirement(**v) for t in ("input","control","measurement") for v in doc[t]]
    obs = {(v["metric"],v["group"]):(v["value"],v["count"]) for v in evidence["observations"]}
    require(len(tests)==len(obs)==len(evidence["observations"]) and
            assess(doc["claim"],tests,obs)["passed"],"setup failed")
    print(len(tests),"admission checks passed")


if __name__=="__main__":
    action = sys.argv[1]
    sources,out,spec = map(Path,sys.argv[2:])
    require(action in ("check","verify"),"expected check or verify")
    if action=="check":
        qualify(sources,out,spec)
    verify(out,spec)
