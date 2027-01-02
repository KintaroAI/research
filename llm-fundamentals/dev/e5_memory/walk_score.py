"""F655. Compare unchanged query IDs and charge the growing archive once per policy."""
from pathlib import Path
import sys

import numpy as np

from .audit import load, log, require, save
from .cap_index import FIELDS, budget
from .graph_gate import GROUPS, available, examples, reference
from .graph_score import distribution, evaluate, paired, timed
from .growth_walk import ARMS, N, PREFIXES, same_endpoint
from .model import digest
from .pending_run import manifest
from .pending_score import changes


SEED = 655
RANKS = ("Flat","Bound",*ARMS,"Semantic","MatchPending","MatchDeferred")


def rankings(n,flat,bound,rows):
    require([r["i"] for r in rows]==list(range(available(n))) and
            len(rows)==len(flat)==len(bound),"prefix order")

    def four(ids):
        require(0<len(ids)<=4 and len(set(ids))==len(ids) and min(ids)>=0 and max(ids)<n,
                "invisible or duplicate result")
        return ids+[-1]*(4-len(ids))

    data = dict(Flat=[four(r["ranking"]) for r in flat],Bound=[four(r["ranking"]) for r in bound],
                Semantic=[four(r["semantic"]) for r in rows])
    for arm in ARMS:
        data[arm] = [four(r[arm]["answer"]["ranking"]) for r in rows]
        data["Match"+arm] = [four(r["matched"][arm]) for r in rows]
    return data


def bill(n,last,inserts,flat,bound,rows,live,replay,paid):
    """No double charging for old writes. Path has one endpoint trial only."""
    cap = budget(n)
    require(cap==352+94*max(0,n.bit_length()-11) and
            all(r["reads"]==n for r in flat),"score schedule")
    build = int(inserts[:n,0].sum())
    graph = live["stats"]
    require(graph["n"]==n and live["queries"]==len(rows) and
            live["bound_reads"]==sum(t["reads"] for t in bound),"graph or control work")
    cost = dict(cap=cap,graph=graph,writes=timed(*inserts[:n,:2].T),
                increment=timed(*inserts[last:n,:2].T),
                semantic=distribution([r["Deferred"]["extra"]["semantic_prefix_reads"] for r in rows]),
                matched=distribution([r["matched"]["reads"] for r in rows]))
    for arm,items in (("Flat",flat),("Bound",bound),*((a,[r[a]["answer"] for r in rows]) for a in ARMS)):
        reads = [r["reads"] for r in items]
        times = [r["ns"] if "ns" in r else round(r["ms"]*1e6) for r in items]
        charged = cost[arm] = timed(reads,times)
        paid[arm] += charged["total"]
        writes = 0 if arm=="Flat" else build
        charged.update(build=writes,cumulative_queries=paid[arm],cumulative_total=paid[arm]+writes)
        if arm=="Flat":
            continue
        require(all(4<=r["reads"]<=r["budget"]==r["bound"]==cap for r in items),"walk cap")
        charged.update(entries=distribution([r["base"] for r in items]),
                       edges=distribution([r["edge_reads"] for r in items]))
        if arm=="Bound":
            continue
        check = replay[arm]
        require(check["reads"]==charged["total"] and check["queries"]==len(items) and
                all(check[k]==sum(r[k] for r in items) for k in
                    ("base","upper","expansions","edge_reads","visit_reads","visit_writes",
                     "visit_resets","queue_checks","queue_writes")) and
                all(check[k]==sum(r[arm]["extra"][k] for r in rows) for k in
                    ("chain_reads","semantic_reads","semantic_attempts","chain_attempts",
                     "fifo_checks","fifo_skips","fifo_writes","rescues","semantic_prefix_reads")),
                (arm,"query costs"))
        charged.update(check)
    return cost


def identities(flags,keys,history):
    """Track query identities conditional on exact success at each prefix.

    Dropped excludes queries which Flat itself ceased to solve. Returned
    requires at least one earlier kept hit and a gap at the preceding size.
    """
    def ids(mask):
        return {keys[i] for i in np.flatnonzero(mask)}

    flat = ids(flags["Flat"])
    result = {}
    for arm,ok in flags.items():
        hit = ids(ok)
        now = hit & flat
        previous,ever,common = history.get(arm,(set(),set(),now))
        survived = common & now
        result[arm] = dict(retained=sorted(now),gained=sorted(hit-flat),lost=sorted(flat-hit),
                           survived=sorted(survived),returned=sorted((now&ever)-previous),
                           dropped=sorted((previous&flat)-now))
        history[arm] = now,ever|now,survived
    return result


def assess(panel,keys,results,history,interval):
    scale = {}
    for name,indices in keys.items():
        if not indices:
            continue
        batch = {a:[results[a][i] for i in indices] for a in RANKS}
        scale[name],flags = evaluate(panel,indices,batch)
        if name!="old":
            continue
        flat = flags["Flat"]
        for a,mask in flags.items():
            scale[name][a].update(retention=interval(mask,flat),
                                  vs_pending=interval(mask.astype(int)-flags["Pending"],flat))
        scale["ids"] = identities(flags,indices,history)
        scale["changes"] = changes(flags["Deferred"],flags["Pending"],flat,indices)
        scale["matched_changes"] = changes(flags["MatchDeferred"],flags["MatchPending"],flat,indices)
        scale["fallback_changes"] = changes(flags["Deferred"],flags["Semantic"],flat,indices)
    return scale


def score(g,src,deferred,panel,refs,out,live,replay,gate):
    sizes = PREFIXES[g]
    records = list(log(src/"results.jsonl"))
    require([(r["n"],r["i"]) for r in records]==[(n,i) for n in sizes for i in range(available(n))],
            (g,"original graph requests"))
    inserts = np.load(src/"inserts.npy",allow_pickle=False)
    require(inserts.dtype==np.int64 and inserts.shape==(N,len(FIELDS)) and
            tuple(FIELDS[:2])==("reads","ns") and (inserts[:,0]<=inserts[:,3]).all(),
            "historical write charges")
    groups = {k:[i for i,r in enumerate(panel) if r["group"]==k] for k in GROUPS}
    groups["first"] = list(examples(panel).values())
    interval = paired(panel,groups["old"],seed=SEED)
    history,scales = {},{}
    paid = dict.fromkeys(("Flat","Bound",*ARMS),0)
    last = 0
    for n in sizes:
        key = f"{g}/{n}"
        path = out/g/str(n)
        require(live[key]["snapshot"]==replay[key]["snapshot"]==gate["snapshots"][g][str(n)],
                (key,"snapshot identity"))
        rows = load(path/"records.json")
        visible = available(n)
        flat = [refs[n,i]["Flat"] for i in range(visible)]
        old = [r["Bound"] for r in records if r["n"]==n]
        selected = rankings(n,flat,old,rows)
        keys = {k:[i for i in ids if i<visible] for k,ids in groups.items()}
        scale = assess(panel,keys,selected,history,interval)
        charge = bill(n,last,inserts,flat,old,rows,live[key]["result"],replay[key]["result"],paid)
        scale["cost"] = charge
        scale["fallback"] = [r["i"] for r in rows if r["Deferred"]["extra"]["rescues"]]
        require(len(scale["fallback"])==charge["Deferred"]["rescued"], "rescue count")
        old_hits = scale["old"]
        scale["quality"] = 10*old_hits["Deferred"]["kept"]>=9*old_hits["Flat"]["all"]
        scale["cheaper"] = charge["Deferred"]["cumulative_total"]<charge["Flat"]["cumulative_total"]
        scale["passed"] = scale["quality"] and scale["cheaper"]
        scales[str(n)] = scale
        last = n
        print(g,n,"kept",{k:old_hits[k]["kept"] for k in ("Flat","Bound",*ARMS)},
              "cumulative",charge["Deferred"]["cumulative_total"],"fallback",len(scale["fallback"]),
              "passed",scale["passed"],flush=True)
    endpoint = same_endpoint(out/g/str(N),deferred/g/"original")
    require(endpoint==live[f"{g}/{N}"]["result"]["endpoint"] and
            all(scales[str(N)]["cost"][a]["reads"]==endpoint[a] for a in ARMS),"endpoint work")
    if g=="Cheap":
        require(paid["Flat"]==222038016 and scales[str(N)]["cost"]["Bound"]["cumulative_total"]
                ==90831721 and scales[str(N)]["old"]["Bound"]["kept"]==545,"F639 bills or hits")
    common = {a:scales[str(N)]["ids"][a]["survived"] for a in RANKS}
    return dict(scales=scales,common=common,endpoint=endpoint,passed=all(s["passed"] for s in scales.values()))


def run(prior,cap,edge,deferred,out,spec):
    from .walk_gate import verify

    gate = verify(prior,cap,edge,deferred,out,spec)
    require(not (out/"summary.json").exists(),"fresh scoring")
    live,replay = (manifest(out,name)["records"] for name in ("live","replay"))
    refs = reference(prior)
    panel = load(prior/"panel.json")
    report = {g:score(g,src,deferred,panel,refs,out,live,replay,gate) for g,src in
              (("Cheap",cap),("Path",edge/"original"))}
    report.update(passed=report["Cheap"]["passed"],seed=SEED,draws=20000,
                  files={f:digest(out/f) for f in ("qualification.json","live.json","replay.json")})
    save(out/"summary.json",report)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
