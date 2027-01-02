"""F663. Check four full six-bit builds against the raw graph and F661."""
from pathlib import Path
import sys

import numpy as np

from .audit import load,require,save
from .dual_placement import N,QUERIES as Q,orders
from .edge_gate import baseline
from .graph_gate import GROUPS,examples
from .graph_score import evaluate,paired
from .model import digest
from .pending_run import manifest
from .quant_order_score import (CONTRASTS as OLD, EXPECTED, account, canonical, common,
                                losses, paired_old, partition)
from .six_gate import verify
from .six_keys import STRIDE

SEED,DRAWS = 663,20000
ARMS = ("Flat","QFlat","RR","QQ","Four")
CONTRASTS = (*OLD,"QQ-Four")


def score(prior,cap,place,deferred,quant,previous,out,proof):
    panel = load(prior/"panel.json")
    groups = {g:[i for i,p in enumerate(panel) if p["group"]==g] for g in GROUPS}
    groups["first"] = list(examples(panel).values())
    interval = paired(panel,groups["old"],seed=SEED,draws=DRAWS)
    exact = load(out/"exact.json")
    old = load(previous/"audit.json")
    control = load(deferred/"summary.json")["Cheap"]["placements"]
    placements,details = {},{}
    trials = {g:[] for g in groups}
    for name,order in orders().items():
        first = name=="original"
        raw = baseline(cap,place,name)
        folder = out/name
        four = quant if first else previous/name
        saved = np.load(folder/"placement.npy",allow_pickle=False)
        require(saved.dtype==np.int64 and np.array_equal(order,saved),name)
        records = dict(RR=load(deferred/"Cheap"/name/"records.json"),QQ=load(folder/"QQ/records.json"))
        ranks = {a:exact[a]["ranking"] for a in ("Flat","QFlat")}
        ranks["Four"] = canonical(load(four/"QQ/records.json"),order)
        ranks.update({a:canonical(rows,order) for a,rows in records.items()})
        p = placements[name] = {}
        for g,keys in groups.items():
            p[g],hits = evaluate(panel,keys,{a:[r[i] for i in keys] for a,r in ranks.items()})
            require(p[g]["Flat"]["all"]==EXPECTED[g],(name,g,"reference"))
            trials[g].append(hits)
        paired_old(p,groups["old"],trials["old"][-1],interval,CONTRASTS)
        p.update(losses(folder,panel,order,records["QQ"],p["ids"]))
        cost,storage,detail = account(raw,folder,records,control[name]["cost"],p["cutoff_ties"],
                                      0 if first else order.nbytes,stride=STRIDE)
        details[name] = detail
        require(p["old"]["RR"]["kept"]==control[name]["old"]["Deferred"]["kept"],
                (name,"raw control"))
        decision = dict(quality=p["old"]["QQ"]["kept"]>=522,cheaper=cost["QQ"]["total"]<N*Q,
                        smaller=storage["packed_bytes"]*4<=storage["raw_bytes"])
        p.update(cost=cost,storage=storage,decision=decision,passed=all(decision.values()))
        require(p["ids"]["Four"]==old["placements"][name]["ids"]["QQ"],"F661 changed")
        print(name,"QQ",p["old"]["QQ"]["kept"],"RR",p["old"]["RR"]["kept"],
              "charged",cost["QQ"]["total"],"bytes",storage["packed_bytes"],decision,flush=True)
    shared = {}
    for g,records in trials.items():
        shared[g],hits = common(records,ARMS)
        if g=="old":
            old = hits
    contrasts = dict(old=shared["old"])
    paired_old(contrasts,groups["old"],old,interval,CONTRASTS)
    del contrasts["old"]
    ids = contrasts["ids"]
    require(ids["RR"]["retained"]==proof["shared"]["RR"] and shared["old"]["RR"]["kept"]==493,
            "F652 common IDs")
    lost = partition(ids["QQ"]["lost"],ids["QFlat"]["lost"])
    within_rr = partition(contrasts["changes"]["QQ-RR"]["lost"],ids["QFlat"]["lost"])
    decision = {k:all(p["decision"][k] for p in placements.values()) for k in decision}
    details.update(source_jsonl_bytes=(prior/"windows.jsonl").stat().st_size,cue_bytes=Q*3072,
                   raw_keys=N*3072,packed_keys=N*STRIDE,
                   new_scores=sum(p["cost"]["QQ"]["total"] for p in placements.values()))
    return dict(placements=placements,common=shared,**contrasts,losses=lost,within_rr=within_rr,
                diagnostics=details,decision=decision,passed=all(decision.values()),seed=SEED,draws=DRAWS)


def run(prior,cap,place,deferred,quant,previous,out,spec):
    proof = verify(prior,cap,place,deferred,quant,previous,out,spec)
    require(not (out/"summary.json").exists(),"fresh scoring")
    docs = ("qualification.json","live.json","replay.json")
    files = {f:digest(out/f) for f in docs}
    replay = manifest(out,"replay")
    require(replay["queries"]==4*Q and replay["files"]["live.json"]==files["live.json"]
            and replay["files"]["qualification.json"]==files["qualification.json"],"trial evidence")
    result = score(prior,cap,place,deferred,quant,previous,out,proof)
    require(all(digest(out/f)==h for f,h in files.items()),"changed manifest")
    save(out/"summary.json",dict(files=files,**result))
    print("shared QQ",result["common"]["old"]["QQ"],"passed",result["passed"],flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
