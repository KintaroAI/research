"""F640. Rejoin positional graph answers and canonical witnesses at the same endpoint."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .cap_cost import check_cost
from .dual_audit import placements
from .graph_audit import PINNED, digest, distances, load
from .growth_audit import GROUPS, SCALES, addresses, inputs


N, Q = 131072, 934
TREES = ("WideTime","WideNear","Dual")
GRAPHS = ("H32","Cut","Same","Bound")
ARMS = ("Flat", *TREES, *GRAPHS)
EXACT = dict(old=580, first=171, two=13, three=1, four=0, newer=146)


def check(ok, where):
    if not ok:
        raise ValueError(f"F640 audit mismatch at {where}")


def endpoint(folder, history):
    """Consume the complete schedule in order. Only final-size requests enter F640."""
    rows = []
    with (folder/"results.jsonl").open() as stream:
        for n in SCALES if history else (N,):
            for i in range(Q if n==N else 766):
                row = json.loads(next(stream))
                check((row["n"],row["i"])==(n,i), (folder,n,i,"alignment"))
                if n==N:
                    rows.append(row)
        check(next(stream,None) is None, (folder,"extra requests"))
    return rows


def schedules(dual):
    cert = load(dual/"qualification.json")["placement"]
    plans = placements()
    check((cert["orders"],cert["queries"],cert["comparisons"])==(4,Q,Q*N) and
          cert["top4_ties"]==cert["boundary_ties"]==0 and cert["minimum_gap"]>0 and
          not cert["reordered"], "F632 scan certificate")
    replay = load(dual/"replay.json")
    for name,order in plans.items():
        check(sha256(order.tobytes()).hexdigest()==cert["sha256"][name] and
              np.array_equal(np.sort(order),np.arange(N)), (name,"mapping"))
        check(replay[name]["count"]==(6296 if name=="original" else Q) and
              digest(dual/name/"results.jsonl")==replay[name]["files"]["results.jsonl"],
              (name,"F632 replay"))
    return plans


def canonical(x, cues, exact, order, records, stock, forest):
    """Graph positions need translation once. Tree leaves are already F624 IDs."""
    pos = np.argsort(order)
    check(np.array_equal(order[pos],np.arange(N)), "invertibility")
    ranks = {a:[] for a in ARMS}
    for i,(row,reference,tree) in enumerate(zip(records,stock,forest,strict=True)):
        base = exact[N,i]["Flat"]["ranking"]
        ranks["Flat"].append(base)
        same = ("ranking","distances","reads")
        check(all(row["H32"][k]==reference["H32"][k] for k in same) and
              reference["H32"]["ns"]>0, (i,"H32 replay"))
        if not row["Cut"]["clipped"]:
            check(all(row["Cut"][k]==row["H32"][k] for k in same), (i,"completed Cut"))
        ids, values = [], []
        for arm in GRAPHS:
            idx,dist = row[arm]["ranking"],row[arm]["distances"]
            check(addresses(idx,N,4) and len(dist)==4 and
                  list(zip(dist,idx))==sorted(zip(dist,idx)), (i,arm,"local rank"))
            original = order[idx].tolist()
            ranks[arm].append(original)
            ids.extend(original)
            values.extend(dist)
        check(np.array_equal(distances(x[ids],cues[i]),values), (i,"remapped distances"))
        for arm in TREES:
            trial = tree[arm]
            leaves = trial["leaves"]
            check(trial["reads"]==2020 and addresses(leaves,N,len(leaves)) and
                  np.all(np.diff(pos[leaves])>0), (i,arm,"leaf order"))
            scores = np.einsum("ij,j->i",x[leaves],cues[i],dtype=np.float64,optimize=False)
            top = np.argsort(-scores,kind="stable")[:4]
            winners = [leaves[j] for j in top]
            check(winners==trial["ranking"] and np.array_equal(scores[top],trial["scores"]) and
                  set(base).intersection(leaves)<=set(winners), (i,arm,"canonical ranking"))
            ranks[arm].append(winners)
    return ranks


def groups(panel):
    result = {g:[i for i,p in enumerate(panel) if p["group"]==g] for g in GROUPS}
    first = {}
    for i in result["old"]:
        first.setdefault(panel[i]["support"][0],i)
    result["first"] = list(first.values())
    check(len(first)==192 and all(len(result[g])==n for g,n in GROUPS.items()), "group sizes")
    return result


def damaged(order, ranks, panel, eligible):
    """How often would untranslated positions look like the right old record?"""
    pos = np.argsort(order)
    return {arm:sum(panel[i]["support"][0] in pos[ranks[arm][i]] for i in eligible)
            for arm in ("Flat",*GRAPHS)}


def intervals(panel, success, saved):
    names = sorted({p["article"] for p in panel if p["group"]=="old"})
    check(len(names)==43, "old article count")
    def tally(ids):
        return np.bincount([names.index(panel[i]["article"]) for i in ids],minlength=43)
    draws = np.random.default_rng(640).multinomial(43,[1/43]*43,size=20000)
    kept = {a:tally(ids & success["Flat"]) for a,ids in success.items()}
    reps = {a:draws@counts for a,counts in kept.items()}
    check(min(reps["Flat"])>0, "empty resample")
    for arm in ARMS:
        for ref in (None,"H32","Same","Dual","Bound"):
            field = "retention" if ref is None else "vs_"+ref.lower()
            point = (kept[arm].sum()-(0 if ref is None else kept[ref].sum()))/580
            sample = (reps[arm]-(0 if ref is None else reps[ref]))/reps["Flat"]
            ci = np.percentile(sample,[2.5,97.5])
            item = saved[arm][field]
            check(item["point"]==point and item["articles"]==43 and
                  np.allclose(ci,item["ci95"],atol=1.e-12,rtol=0), (arm,field,"old interval"))


def score(panel, group, keys, ranks, saved):
    truth = {i:set(panel[i]["support"]) for i in keys}
    success, report = {}, {"queries":len(keys)}
    check(saved is None or saved["queries"]==len(keys), (group,"count"))
    for arm in ARMS:
        answers = {i:set(ranks[arm][i]) for i in keys}
        won = success[arm] = {i for i in keys if truth[i]<=answers[i]}
        base = success["Flat"]
        check(len(base)==EXACT[group], (group,"exact successes"))
        common = [len(answers[i].intersection(ranks["Flat"][i])) for i in keys]
        item = dict(all=len(won),any=sum(bool(answers[i]&truth[i]) for i in keys),
                    kept=len(won&base),lost=len(base-won),gained=len(won-base),
                    distinct=len({j for i in won for j in truth[i]}),
                    overlap=sum(common),same_set=common.count(4),
                    same_order=sum(ranks[arm][i]==ranks["Flat"][i] for i in keys),
                    same_first=sum(ranks[arm][i][0]==ranks["Flat"][i][0] for i in keys))
        if saved is not None:
            check(all(saved[arm][k]==v for k,v in item.items()), (group,arm,"score"))
        report[arm] = item
    if group=="old":
        intervals(panel,success,saved)
    return report, {arm:won & success["Flat"] for arm,won in success.items()}


def common(success, saved):
    result = {}
    base = success["original"]["Flat"]
    check(all(v["Flat"]==base for v in success.values()), "changed denominator")
    for arm in ARMS:
        counts = [sum(i in order[arm] for order in success.values()) for i in base]
        hist = [counts.count(k) for k in range(5)]
        result[arm] = dict(kept=hist[4], union=len(base)-hist[0], hist=hist)
        if saved is not None:
            check(all(saved[arm][k]==v for k,v in result[arm].items()), (arm,"intersection"))
    return result


def costs(folder, stock, rows, saved):
    stats = np.load(folder/"inserts.npy",allow_pickle=False)
    native = np.load(stock/"inserts.npy",allow_pickle=False)
    check(native.dtype==np.int64 and native.shape==(N,2) and native[0,0]==0 and
          (native[1:,0]>0).all() and (native[:,1]>0).all(), "stock inserts")
    work = check_cost(stats,rows,N)
    result = {}
    for arm in ("Flat",*GRAPHS):
        build = 0 if arm=="Flat" else int((stats if arm=="Bound" else native)[:,0].sum())
        queries = Q*N if arm=="Flat" else sum(r[arm]["reads"] for r in rows)
        item = result[arm] = dict(build=build,queries=queries,total=build+queries)
        check(all(saved[arm][k]==v for k,v in item.items()), (arm,"endpoint charges"))
    check(result["Bound"]["total"]==work["reads"]<=work["bound"]==145403794+Q*1010,
          "writes plus endpoint only")
    return result,work


def checked_files(root, hashes, needed):
    check(set(needed)<=hashes.keys(), (root,"missing files"))
    for f in needed:
        check(digest(root/f)==hashes[f], (root,f,"digest"))


def snapshot(folder, stock, replay, work, rows, original):
    check((replay["n"],replay["queries"])==(N,Q), (folder,"endpoint coverage"))
    for root,kind,arms in ((folder,"bounded",("Bound",)),(stock,"native",("Cut","Same"))):
        meta = load(root/"snapshots.json")
        check([m["n"] for m in meta]==(list(SCALES) if original else [N]), "sizes")
        meta = meta[-1]
        log = replay[kind]
        graph = log["audit"]
        path = root/f"snapshot_{N}.bin"
        check(log["bytes"]==meta["bytes"]==path.stat().st_size and
              log["sha256"]==meta["sha256"] and graph["n"]==N and graph["level"]==meta["level"]
              and graph["max_base_degree"]<=32 and graph["max_upper_degree"]<=16
              and log["max_error"]<=2.e-6, (root,"snapshot or distances"))
        if original:
            check(digest(path)==meta["sha256"], (kind,"original snapshot"))
        else:
            check(replay["files"][str(path.relative_to(folder))]==meta["sha256"],
                  (kind,"replayed snapshot"))
        if kind=="bounded":
            store = work["storage"]
            check(graph["reachable"]==N and graph["edges"]==graph["checked"]==store["semantic_edges"]
                  and graph["chain_edges"]==store["chain_edges"] and meta["bytes"]==store["snapshot_bytes"]
                  and meta["level"]==store["level"] and meta["allocated_bytes"]==store["allocated_at_n"]
                  and meta["scratch_bytes"]==store["scratch_at_n"], "bounded index")
        else:
            check(graph["checked"]==graph["chain_edges"]==0 and
                  log["clipped"]==work["cut"]["clipped"], "stock accounting")
        check(log["trace_scores"]==sum(r[a]["reads"] for r in rows for a in arms),
              (root,"replayed comparisons"))
    if not original:
        native, limited = replay["native"], replay["bounded"]
        check(replay["queries"]==Q and replay["checks"]==4*Q and replay["work"]==work and
              replay["trace_scores"]==native["trace_scores"]+limited["trace_scores"] and
              replay["rescored"]==native["rescored"]+limited["rescored"] and
              replay["edge_scores"]==limited["audit"]["checked"] and
              replay["clipped"]==native["clipped"] and
              replay["max_error"]==max(native["max_error"],limited["max_error"]), "replay totals")


def provenance(out, cap, stock, plans):
    names = [k for k in plans if k!="original"]
    checked_files(out,load(out/"live.json")["files"],[f"{k}/live.json" for k in names])
    checked_files(out,load(out/"replay.json")["files"],["live.json",*(f"{k}/replay.json" for k in names)])
    base = ["inserts.npy","results.jsonl","snapshots.json"]
    checked_files(cap,load(cap/"audit.json")["files"],[*base,"replay.json","summary.json"])
    checked_files(stock,load(stock/"audit.json")["sha256"],base)
    reports = {"original":load(cap/"replay.json")["snapshots"][-1]}
    needed = [*base,f"snapshot_{N}.bin"]
    for name in names:
        folder = out/name
        report = reports[name] = load(folder/"replay.json")
        checked_files(folder,report["files"],["placement.npy","live.json",*needed,
                                               *(f"stock/{f}" for f in needed)])
        live = load(folder/"live.json")
        check(live["files"]=={k:h for k,h in report["files"].items() if k!="live.json"} and
              all(s["order"]==name and s["n"]==N and s["queries"]==Q and
                  s["placement_sha256"]==sha256(plans[name].tobytes()).hexdigest()
                  for s in (live,report)), (name,"live and replay identity"))
    return reports


def decide(reports):
    check(len(reports)==4 and Q*N==122421248, "placement coverage")
    return all(item["old"]["Bound"]["kept"]>=522 and item["cost"]["Bound"]["total"]<Q*N
               for item in reports.values())


def run(prior, stock, cap, dual, out, spec, archive):
    from .place_gate import verify
    verify(prior,stock,cap,dual,out,spec,archive)
    checked_files(prior,PINNED,PINNED)
    plans = schedules(dual)
    reports = provenance(out,cap,stock,plans)
    x,cues,exact = inputs(prior)
    panel = load(prior/"panel.json")
    keys = groups(panel)
    summary = load(out/"summary.json")
    negative = load(out/"qualification.json")["damaged"]
    check(summary["placements"].keys()==plans.keys(), "order keys")
    places, won = {}, {g:{} for g in keys}
    for name,order in plans.items():
        original = name=="original"
        folder = cap if original else out/name
        base = stock if original else folder/"stock"
        if not original:
            saved_order = np.load(folder/"placement.npy",allow_pickle=False)
            check(saved_order.dtype==np.int64 and np.array_equal(saved_order,order),
                  (name,"arrival sequence"))
        rows = endpoint(folder,original)
        ranks = canonical(x,cues,exact,order,rows,endpoint(base,original),endpoint(dual/name,original))
        saved = summary["placements"][name]
        bill,work = costs(folder,base,rows,saved["cost"])
        if original:
            check((bill["Bound"]["build"],bill["H32"]["build"])==(87094009,427856222),
                  "F639 build charges")
        else:
            live = load(folder/"live.json")
            check((bill["Bound"]["build"],bill["H32"]["build"])==
                  (live["bounded_writes"],live["stock_writes"]), (name,"live charges"))
        snapshot(folder,base,reports[name],work,rows,original)
        record = places[name] = dict(cost=bill,work=work,order_sha256=sha256(order.tobytes()).hexdigest())
        for group,indices in keys.items():
            doc = saved.get(group) if group=="first" else saved[group]
            record[group],won[group][name] = score(panel,group,indices,ranks,doc)
        if not original:
            counts = damaged(order,ranks,panel,won["old"][name]["Flat"])
            check(counts["Flat"]==negative[name]<=.05*580, (name,"wrong address control"))
            record["damaged"] = counts
    across = {group:common(per_order,summary["common"].get(group) if group=="first"
                           else summary["common"][group]) for group,per_order in won.items()}
    check([across["old"][a]["kept"] for a in TREES]==[48,75,45] and
          [places["original"]["old"][a]["kept"] for a in GRAPHS]==[561,561,561,545],
          "published controls")
    passed = decide(places)
    check(summary["passed"] is passed, "decision")
    files = {f:digest(out/f) for f in ("live.json","replay.json","summary.json","qualification.json")}
    audit = dict(queries=4*Q,placements=places,common=across,passed=passed,files=files,
                 seed=640,draws=20000)
    (out/"audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    print("F640 retained", [v["old"]["Bound"]["kept"] for v in places.values()],
          "all four",across["old"]["Bound"]["kept"],"passed",passed)


if __name__=="__main__":
    if len(sys.argv)!=8:
        sys.exit("usage: python -m e5_memory.place_audit PRIOR STOCK CAP DUAL OUT SPEC ARCHIVE")
    run(*map(Path,sys.argv[1:]))
