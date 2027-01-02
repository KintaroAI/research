"""F661. Translate immutable graph positions once, then score by canonical ID."""
from pathlib import Path
import sys

import numpy as np

from .audit import load,require,save
from .cap_index import FIELDS,budget
from .dual_placement import N,QUERIES as Q,orders
from .edge_gate import baseline
from .graph_gate import GROUPS,examples
from .graph_score import evaluate,paired,timed
from .growth_walk import read
from .model import digest
from .pending_run import manifest
from .pending_score import changes
from .quant_order_gate import verify
from .quant_score import calls,charge,identities,rank
from .quant_walk import SNAP


SEED,DRAWS = 661,20000
ARMS = ("Flat","QFlat","RR","QQ")
CONTRASTS = ("QQ-RR","QQ-QFlat","QFlat-Flat")
EXPECTED = dict(old=580,first=171,newer=146,two=13,three=1,four=0)


def canonical(rows,order):
    require([r["i"] for r in rows]==list(range(Q)),"query IDs")
    ids = [r["Deferred"]["answer"]["ranking"] for r in rows]
    require(all(len(set(v))==len(v)==4 and all(type(j) is int and 0<=j<N for j in v)
                for v in ids),"local IDs")
    return order[ids].tolist()


def paired_old(report,keys,hits,interval,contrasts=CONTRASTS):
    """Always draw from the same 43 articles and divide by sampled Flat hits."""
    flat = hits["Flat"]
    require(flat.sum()==580,"old eligibility")
    report["ids"] = {a:identities(keys,v,flat) for a,v in hits.items()}
    for a,v in hits.items():
        report["old"][a]["retention"] = interval(v,flat)
    effects,swaps = {},{}
    for contrast in contrasts:
        a,b = contrast.split("-")
        effects[contrast] = interval(hits[a].astype(int)-hits[b],flat)
        swaps[contrast] = changes(hits[a],hits[b],flat,keys)
    report.update(effects=effects,changes=swaps)


def partition(ids,misses):
    return dict(qflat_hit=sorted(set(ids)-set(misses)),qflat_miss=sorted(set(ids)&set(misses)))


def common(records,arms=ARMS):
    """Histograms use the exact-hit subset. 'all' counts annotated hits on all orders."""
    report,shared = {},{}
    require(len(records)==4 and all(np.array_equal(r[a],records[0][a])
            for r in records for a in ("Flat","QFlat")),"exhaustive baseline changed")
    for arm in arms:
        v = np.sum([r[arm] for r in records],axis=0)
        shared[arm] = v==4
        hist = np.bincount(v[records[0]["Flat"]],minlength=5).tolist()
        report[arm] = dict(all=int(shared[arm].sum()),kept=hist[4],union=sum(hist[1:]),hist=hist)
    return report,shared


def losses(folder,panel,order,rows,ids):
    trace = read(folder/"QQ","Deferred")
    eligible = set(ids["Flat"]["retained"])
    wanted = set(ids["QQ"]["lost"])
    absent,ranked_out = [],[]
    ties = wrong = 0
    for i,row in enumerate(rows):
        _,local,d,u = calls(trace,i)
        w = row["Deferred"]["answer"]
        local,d = local[u:],d[u:]
        found,tie = rank(local,d)
        require(found==w["ranking"] and u==w["upper"] and len(local)==w["base"],
                (i,"QQ base results"))
        ties += int(tie)
        if i in eligible:
            target, = panel[i]["support"]
            wrong += int(target in found)
            if i in wanted:
                (ranked_out if target in order[local] else absent).append(i)
    require(sorted(absent+ranked_out)==ids["QQ"]["lost"],"lost-target partition")
    return dict(losses=dict(absent=absent,ranked_out=ranked_out,
                           **partition(wanted,ids["QFlat"]["lost"])),
                cutoff_ties=ties,untranslated=wrong)


def account(raw,folder,records,old,ties,address_bytes,stride=388):
    live,replay,packed = (load(folder/f) for f in ("live.json","replay.json","packed.json"))
    build = live["build"]["Quant"]
    compact = (folder/"Quant/compact.bin").stat().st_size
    expanded = (folder/"Quant"/SNAP).stat().st_size
    raw_bytes = (raw/SNAP).stat().st_size
    require(packed["packed_bytes"]==compact==expanded-N*(3072-stride) and
            packed["expanded_bytes"]==build["bytes"]==expanded and
            packed["payload_bytes"]==N*stride and packed["restored_sha256"]==build["sha256"] and
            packed["topology_digest"]==build["topology_digest"] and
            packed["graph_allocated_bytes"]==build["stats"]["allocated_bytes"],"storage")
    storage = dict(raw_bytes=raw_bytes,packed_bytes=compact,ratio=compact/raw_bytes,
                   expanded_bytes=expanded,address_bytes=address_bytes)
    cost = {k:dict(queries=Q,build=0,reads=N*Q,total=N*Q) for k in ("Flat","QFlat")}
    qq = charge("QQ",records["QQ"],live,replay,ties)
    detail = dict(pack=packed,verification_seconds=replay["records"]["QQ"]["seconds"])
    for arm,root in (("RR",raw),("QQ",folder/"Quant")):
        meta = load(root/"snapshots.json")[-1]
        stats = np.load(root/"inserts.npy",allow_pickle=False)
        require(stats.shape==(N,len(FIELDS)) and stats.dtype==np.int64,"writes")
        writes = {key:int(col.sum()) for key,col in zip(FIELDS,stats.T,strict=True)}
        work = [r["Deferred"]["answer"] for r in records[arm]]
        require(len(work)==Q and all(4<=w["reads"]<=w["budget"]==budget(N) and w["ns"]>0
                for w in work),(arm,"query budget"))
        reads = sum(w["reads"] for w in work)
        total = writes["reads"]+reads
        cost[arm] = dict(queries=Q,build=writes["reads"],reads=reads,total=total)
        detail[arm] = dict(writes=writes,queries=timed([w["reads"] for w in work],[w["ns"] for w in work]),
                           worst_case=writes["bound"]+budget(N)*Q,allocated_bytes=meta["allocated_bytes"],
                           scratch_bytes=meta["scratch_bytes"],edges=meta["edges"],
                           rescues=sum(r["Deferred"]["extra"]["rescues"] for r in records[arm]))
    require(qq["refresh"]==0 and detail["QQ"]["writes"]==build["totals"] and
            detail["RR"]["writes"]["bound"]==detail["QQ"]["writes"]["bound"] and
            all(cost["QQ"][k]==qq[k] for k in cost["QQ"]) and
            cost["RR"]["build"]==old["build"] and cost["RR"]["total"]==old["Deferred"]["total"],
            "recorded costs")
    detail["QQ"]["trace"] = qq
    return cost,storage,detail


def score(prior,cap,place,deferred,quant,out,proof):
    panel = load(prior/"panel.json")
    groups = {g:[i for i,p in enumerate(panel) if p["group"]==g] for g in GROUPS}
    groups["first"] = list(examples(panel).values())
    interval = paired(panel,groups["old"],seed=SEED,draws=DRAWS)
    exact = load(quant/"exact.json")
    original = load(quant/"audit.json")
    control = load(deferred/"summary.json")["Cheap"]["placements"]
    placements,details = {},{}
    trials = {g:[] for g in groups}
    for name,order in orders().items():
        first = name=="original"
        raw = baseline(cap,place,name)
        folder = quant if first else out/name
        if not first:
            saved = np.load(folder/"placement.npy",allow_pickle=False)
            require(saved.dtype==np.int64 and np.array_equal(order,saved),name)
        records = dict(RR=load(deferred/"Cheap"/name/"records.json"),QQ=load(folder/"QQ/records.json"))
        ranks = {a:exact[a]["ranking"] for a in ("Flat","QFlat")}
        ranks.update({a:canonical(rows,order) for a,rows in records.items()})
        p = placements[name] = {}
        for g,keys in groups.items():
            p[g],hits = evaluate(panel,keys,{a:[r[i] for i in keys] for a,r in ranks.items()})
            require(p[g]["Flat"]["all"]==EXPECTED[g],(name,g,"reference"))
            trials[g].append(hits)
        paired_old(p,groups["old"],trials["old"][-1],interval)
        p.update(losses(folder,panel,order,records["QQ"],p["ids"]))
        cost,storage,detail = account(raw,folder,records,control[name]["cost"],p["cutoff_ties"],
                                      0 if first else order.nbytes)
        details[name] = detail
        require(p["old"]["RR"]["kept"]==control[name]["old"]["Deferred"]["kept"],
                (name,"raw control"))
        decision = dict(quality=p["old"]["QQ"]["kept"]>=522,cheaper=cost["QQ"]["total"]<N*Q,
                        smaller=storage["packed_bytes"]*4<=storage["raw_bytes"])
        p.update(cost=cost,storage=storage,decision=decision,passed=all(decision.values()))
        if first:
            require(p["passed"] and all(p["ids"][a]==original["ids"][a] for a in ARMS) and
                    all(p["losses"][k]==v for k,v in original["losses"]["QQ"].items()) and
                    cost["QQ"]["total"]==proof["original"]["total"],"F658 changed")
        print(name,"QQ",p["old"]["QQ"]["kept"],"RR",p["old"]["RR"]["kept"],
              "charged",cost["QQ"]["total"],"bytes",storage["packed_bytes"],decision,flush=True)
    shared = {}
    for g,records in trials.items():
        shared[g],hits = common(records)
        if g=="old":
            old = hits
    contrasts = dict(old=shared["old"])
    paired_old(contrasts,groups["old"],old,interval)
    del contrasts["old"]
    ids = contrasts["ids"]
    require(ids["RR"]["retained"]==proof["shared"]["RR"] and shared["old"]["RR"]["kept"]==493,
            "F652 common IDs")
    lost = partition(ids["QQ"]["lost"],ids["QFlat"]["lost"])
    within_rr = partition(contrasts["changes"]["QQ-RR"]["lost"],ids["QFlat"]["lost"])
    decision = {k:all(p["decision"][k] for p in placements.values()) for k in decision}
    details.update(source_jsonl_bytes=(prior/"windows.jsonl").stat().st_size,cue_bytes=Q*3072,
                   raw_keys=N*3072,packed_keys=N*388,
                   new_scores=sum(p["cost"]["QQ"]["total"] for k,p in placements.items()
                                  if k!="original"))
    return dict(placements=placements,common=shared,**contrasts,losses=lost,within_rr=within_rr,
                diagnostics=details,decision=decision,passed=all(decision.values()),seed=SEED,draws=DRAWS)


def run(prior,cap,place,deferred,quant,out,spec):
    proof = verify(prior,cap,place,deferred,quant,out,spec)
    require(not (out/"summary.json").exists(),"fresh scoring")
    docs = ("qualification.json","live.json","replay.json")
    files = {f:digest(out/f) for f in docs}
    replay = manifest(out,"replay")
    require(replay["queries"]==3*Q and replay["files"]["live.json"]==files["live.json"]
            and replay["files"]["qualification.json"]==files["qualification.json"],"trial evidence")
    result = score(prior,cap,place,deferred,quant,out,proof)
    require(all(digest(out/f)==h for f,h in files.items()),"changed manifest")
    save(out/"summary.json",dict(files=files,**result))
    print("shared QQ",result["common"]["old"]["QQ"],"passed",result["passed"],flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
