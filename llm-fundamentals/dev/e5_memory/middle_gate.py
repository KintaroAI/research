"""F622 admission before the open and held-out sweeps. No fitting."""
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .audit import load, log, require, save
from .flat import cache, dot, rank
from .geometry import PIN
from .middle import ARMS, REFS, builders, check_layers, prior
from .middle_open import MiddleHistory, parity
from .model import digest
from .repair import reference
from .repair_gate import check_route
from .route_learn import dataset
from .routing import search
from .trial_open import evaluate
from .verify_flat import cases
from .verify_route import means


ARCHIVE = {
    "transfer.npz":"ded629ad51a383eab247114e19e8cd3d835b55702bc7984e5fcd53f78b5255a5",
    "open.json":"45a7b899d2a8d2e0a4f5ef8be1394e8c84bcd63af22688e4a9d377e86a038cbf",
    "open/copy.jsonl":"af7e3aa9e8cbfc397b1c19dd9a4ea315a82342451aa06fceeea1b648193b7f64",
    "open/fixed.jsonl":"cd764680eadb89b578e4c06f0263fa3155d67527cfde05df1df5941fd4ed7d8f",
    "open/local.jsonl":"b9a4d03bcb0f5e30af3009d2ee7b22d7ceee13a232d9d8320d3bccd64a0f4d2f",
    "open/public.jsonl":"54277865eb1715e2c2dd1fe5c76f683f4645d3dcec5e301557cbb9072e6c006e",
}


def fixtures():
    """One planted target among 32 orthogonal windows, then spoil only its pair."""
    x = np.eye(32,768,dtype=np.float32)
    order = np.arange(len(x))
    first = [order[::w] for w in (2,4,8)]
    q = x[0]
    a = means(x)
    good = search(x,order,order+1,a,first,q,4,1)
    bad = [v.copy() for v in a]
    bad[0][0] *= -1
    lost = search(x,order,order+1,bad,first,q,4,1)
    require(good["ranking"][0]==1 and 1 not in lost["ranking"] and
            good["reads"]==lost["reads"],"pair intervention insensitive")
    bad = [v.copy() for v in a]
    bad[1][0] *= -1
    try:
        check_layers(dict(A=a,H=a,P=bad))
    except ValueError:
        return
    raise ValueError("altered quartet accepted")


def cohorts(rows):
    counts = Counter()
    for row in rows.values():
        gold = set(row["common"]["support"])
        n = len(gold)
        counts["one" if n==1 else "many" if n>1 else "absent"] += 1
        counts["over"] += int(n>4)
        if not gold:
            continue
        a,h = (row["arms"][k] for k in REFS)
        wins = [gold<=set(r["ranking"]) for r in (a,h)]
        if wins==[True,False]:
            counts["loss"] += 1
            t = h["trace"]
            counts["pair"] += int(gold<=set(t["best_middle"]) and
                                  not gold<=set(t["best_visited"]))
        counts["gain"] += int(wins==[False,True])
    expected = dict(one=170,many=300,over=14,absent=30,loss=10,pair=7,gain=5)
    require(len(rows)==500 and counts==expected,"F621 subgroups")
    return counts


def qualify(work,sources,out,spec):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    require(not (out/"qualification.json").exists(),"new destination required")
    observations = []

    def record(metric,group,n):
        observations.append(dict(metric=metric,group=group,count=n,value=1))
        print(metric,group,n,flush=True)

    base = reference()
    run = Path(os.environ["ROUTE_MODELS"])
    merges = builders()
    require(base["arms"]["C"]["step"]==4096 and base["seed"]==619,"C selection")
    record("pinned","checkpoint",1)
    short = Path(os.environ["E5_CACHE"])
    bank = cache(str(short))
    meta = load(short/"meta.json")
    require(digest(run/"replay.json")==PIN["replay.json"] and
            meta["files"]==load(run/"replay.json")["short"] and
            (meta["width"],meta["overlap"])==(120,8),"F615 vectors")
    record("pinned","short",len(meta["files"]))
    for name, wanted in ARCHIVE.items():
        require(digest(prior()/name)==wanted,("F621 changed",name))
    record("pinned","F621",len(ARCHIVE))
    require(base["manifest"]==digest(work/"manifest.json"),"SQuAD manifest")
    x,q,pos = dataset(work,"test")
    require((len(x),len(q))==(2654,8439),"split")
    record("pinned","articles",len(pos))

    rows = {r["case"]:r for r in log(prior()/"open/public.jsonl")
            if r["dataset"]=="longmemeval"}
    for group,n in cohorts(rows).items():
        record("cohort" if group in ("loss","gain","pair") else "support",group,n)
    fixtures()
    for name in ("pair","quartet"):
        record("damage",name,1)
    ns = [1,2,3,4,7,8,15,16,17,255,*range(256,273)]
    for n in ns:
        ordered = np.zeros((n,768),dtype=np.float32)
        ordered[:,0] = 1
        order = np.arange(n)[::-1]
        trees = {name:f(ordered) for name,f in merges.items()}
        check_layers(trees)
        for tree in trees.values():
            check_route(ordered,order,ordered[0],tree)
    for name in ARMS:
        record("tied",name,len(ns))

    # F621 agreements only. Freeze the sample via archive order and remainder.
    chosen = {next(k for k,r in rows.items() if r["arms"]["A"]["trace"]["n_windows"]%8==i
                 and all(r["arms"][a]["scores"].get("all") for a in REFS)) for i in (0,1,4,7)}
    done = set()
    for ds,scale,case in cases("public",sources):
        if ds!="longmemeval" or case.id not in chosen:
            continue
        question, = case.queries
        history = MiddleHistory(bank,merges)
        history.advance(case.records,question.at,0)
        common,answers,traces = evaluate(history,question,case.records,0,False,True)
        cue, = bank.get(question.text,True)
        ids = np.arange(len(history.keys))
        expected = rank(ids,dot(history.keys,cue),history.owners,4)
        for a,stack in history.stacks.items():
            answers[a]["trace"] = traces[a]
            full = search(history.keys,history.order,history.owners,stack,history.first,cue,4,1,True)
            require(full["ranking"]==expected and full["candidates"]==len(ids),"full opening")
        parity(dict(dataset=ds,case=case.id,scale=scale,index=1,common=common,arms=answers),
               rows[case.id])
        done.add(case.id)
        if done==chosen:
            break
    require(done==chosen and len(done)==4,"pilot cases")
    for a in ARMS:
        record("open all",a,len(done))
    for a in REFS:
        record("parity",a,len(done))
    for name in ("pairs","earlier"):
        record("same",name,len(done))
    record("same","singleton",sum("singleton" in rows[k]["arms"]["H"]["trace"] for k in done))
    save(out/"qualification.json",dict(spec_sha256=digest(spec),observations=observations,
         histories=sorted(done),weights=base["arms"]["C"]["sha256"],manifest=base["manifest"]))


def verify(work,out,spec):
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(root))
    from research_lab.preflight import Requirement, assess
    doc,evidence = load(spec),load(out/"qualification.json")
    require(evidence["spec_sha256"]==digest(spec) and doc["plan_sha256"]==digest(root/doc["plan"])
            and evidence["manifest"]==digest(work/"manifest.json")==reference()["manifest"]
            and evidence["weights"]==reference()["arms"]["C"]["sha256"],"setup drift")
    require(all(digest(prior()/name)==h for name,h in ARCHIVE.items()),"prior drift")
    tests = [Requirement(**v) for t in ("input","control","measurement") for v in doc[t]]
    obs = {(v["metric"],v["group"]):(v["value"],v["count"]) for v in evidence["observations"]}
    require(len(tests)==len(obs)==len(evidence["observations"]) and
            assess(doc["claim"],tests,obs)["passed"],"setup failed")
    print(len(tests),"admission checks passed")


if __name__=="__main__":
    action = sys.argv[1]
    work,sources,out,spec = map(Path,sys.argv[2:])
    require(action in ("check","verify"),"expected check or verify")
    if action=="check":
        qualify(work,sources,out,spec)
    verify(work,out,spec)
