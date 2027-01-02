"""F642. Independent endpoint identities, operation bills and four-order survival."""
from pathlib import Path
import sys

import numpy as np

from .audit import require, save
from .cap_cost import FIELDS, check_cost
from .graph_audit import PINNED, digest, distances, load
from .growth_audit import addresses, inputs
from .place_audit import N, Q, EXACT, checked_files, endpoint, groups, schedules


ARMS = ("Flat","Same","Bound","Path")


def intervals(panel):
    """Use common article weights before restricting to old questions solved by Flat."""
    labels = sorted({r["article"] for r in panel if r["group"]=="old"})
    require(len(labels)==43, "old article coverage")
    draws = np.random.default_rng(642).multinomial(43,[1/43]*43,20000)

    def tally(ids):
        return np.bincount([labels.index(panel[i]["article"]) for i in ids],minlength=43)

    def paired(after,before,exact,reported):
        require(len(exact)==580 and after<=exact and before<=exact, "ineligible survival")
        den = draws@tally(exact)
        require(den.min()>0, "empty replicate")
        gained,lost = after-before,before-after
        ratios = (draws@(tally(gained)-tally(lost)))/den
        point = (len(gained)-len(lost))/580
        bounds = np.percentile(ratios,[2.5,97.5])
        require(reported["point"]==point and reported["articles"]==43 and
                np.allclose(bounds,reported["ci95"],atol=1.e-12,rtol=0),"paired article interval")
        return dict(point=point,articles=43,ci95=bounds.tolist(),gained=len(gained),lost=len(lost),
                    retained=len(after&before))
    return paired


def canonical(x,cues,flat,order,base,changed):
    """Check every positional graph winner using the corresponding original vector."""
    ranks = {a:[] for a in ARMS}
    for i,(old,row) in enumerate(zip(base,changed,strict=True)):
        require(all(row[k]==old[k] for k in ("n","i","H32","Cut","Same")), (i,"unchanged controls"))
        ranks["Flat"].append(flat[N,i]["Flat"]["ranking"])
        ids,values = [],[]
        for arm,result in (("Same",old["Same"]),("Bound",old["Bound"]),("Path",row["Bound"])):
            local,d = result["ranking"],result["distances"]
            require(addresses(local,N,4) and len(d)==4 and
                    list(zip(d,local))==sorted(zip(d,local)),(i,arm,"placement ranking"))
            originals = order[local].tolist()
            ranks[arm].append(originals)
            ids.extend(originals)
            values.extend(d)
        require(np.array_equal(distances(x[ids],cues[i]),values), (i,"canonical distances"))
    return ranks


def outcomes(panel,indices,group,ranks,saved,baseline,paired):
    require(saved["queries"]==len(indices), (group,"query count"))
    report = {"queries":len(indices)}
    winners = {}
    exact = np.array([ranks["Flat"][i] for i in indices])
    labels = np.array([panel[i]["support"] for i in indices])
    for arm in ARMS:
        predicted = np.array([ranks[arm][i] for i in indices])
        matches = (labels[:,:,None]==predicted[:,None,:]).any(2)
        overlap = (exact[:,:,None]==predicted[:,None,:]).any(2)
        solved = matches.all(1)
        successes = {i for i,hit in zip(indices,solved) if hit}
        if arm=="Flat":
            hits = successes
            require(len(hits)==EXACT[group], (group,"Flat denominator"))
        winners[arm] = successes&hits
        item = dict(all=len(successes),any=int(matches.any(1).sum()),kept=len(winners[arm]),
                    lost=len(hits-successes),gained=len(successes-hits),
                    distinct=int(np.unique(labels[solved]).size),overlap=int(overlap.sum()),
                    same_set=int(overlap.all(1).sum()),same_first=int((predicted[:,0]==exact[:,0]).sum()),
                    same_order=int((predicted==exact).all(1).sum()))
        for source in ([saved] if arm=="Path" else [saved,baseline]):
            require(all(source[arm][k]==v for k,v in item.items()),(group,arm,"recount"))
        report[arm] = item
    if group=="old":
        for arm,ids in winners.items():
            report[arm]["retention"] = paired(ids,set(),hits,saved[arm]["retention"])
            report[arm]["vs_bound"] = paired(ids,winners["Bound"],hits,saved[arm]["vs_bound"])
    return report,winners


def across(orders,saved,baseline):
    common = {}
    exact = orders["original"]["Flat"]
    require(len(orders)==4 and all(k["Flat"]==exact for k in orders.values()), "common reference")
    result = {}
    for arm in ARMS:
        hits = [block[arm] for block in orders.values()]
        common[arm] = set.intersection(*hits)
        hist = [0]*5
        for i in exact:
            hist[sum(i in h for h in hits)] += 1
        item = dict(kept=len(common[arm]),union=len(set.union(*hits)),hist=hist)
        for source in ([saved] if arm=="Path" else [saved,baseline]):
            require(all(source[arm][k]==v for k,v in item.items()),(arm,"four-order survival"))
        result[arm] = item
    return result,common


def telemetry(stats,extra,meter_bytes):
    """Decompose saturation by the two different list capacities, independent of the overlay."""
    def col(k):
        return stats[:,FIELDS.index(k)]
    require(all(type(x) is int and x>=0 for x in extra.values()) and
            extra["instrumentation_bytes"]==meter_bytes>0,"instrumentation fields")
    offers,evictions = col("offers"),col("evicted")
    saturated = offers-col("accepted")+evictions
    base,remainder = np.divmod(col("cache_reads")-16*saturated,14)
    require(not remainder.any() and (base>=0).all() and (base<=saturated).all() and
            int(base.sum())==extra["base_full"], "base full-list scans")
    upper = saturated-base
    offered,evicted = extra["base_offers"],extra["base_evictions"]
    joined = np.minimum(col("level"),np.r_[0,np.maximum.accumulate(col("level"))[:-1]])
    require(np.maximum(base,offers-16*joined).sum()<=offered<=np.minimum(16,offers-upper).sum()
            and np.maximum(0,evictions-upper).sum()<=evicted<=np.minimum(base,evictions).sum(),
            "base offers or replacements")
    possible,candidates = extra["eligible_lists"],extra["eligible_edges"]
    require(extra["changed"]<=possible<=evicted<=extra["base_full"]<=offered and
            extra["victim_checks"]==candidates-possible and
            candidates<=extra["leg_checks"]<=15*evicted, "two-step candidates")
    require(extra["edge_checks"]==30*extra["base_full"] and
            max(evicted,extra["leg_checks"])<=extra["id_checks"]<=16*30*evicted and
            extra["max_id_checks"]<=16*30*16 and
            extra["max_id_checks"]<=extra["id_checks"]<=len(stats)*extra["max_id_checks"],
            "added comparison counts")
    return dict(extra,base_arcs=2*offered-extra["base_full"])


def snapshot(meta,replay,work,sha):
    index,audit = work["storage"],replay["audit"]
    require(meta["sha256"]==sha==replay["sha256"] and
            meta["bytes"]==replay["bytes"]==index["snapshot_bytes"] and
            meta["scratch_bytes"]==index["scratch_at_n"] and
            meta["allocated_bytes"]==index["allocated_at_n"], "snapshot identity and storage")
    require(audit["reachable"]==audit["n"]==meta["n"]==N and meta["seed"]==624 and
            audit["level"]==index["level"]==meta["level"] and audit["max_base_degree"]<=32 and
            audit["max_upper_degree"]<=16 and audit["chain_edges"]==2*(N-1) and
            audit["checked"]==audit["edges"]==meta["edges"]==index["semantic_edges"], "graph audit")
    require(replay["max_error"]<=2.e-6 and
            4*Q<=replay["rescored"]<=replay["trace_scores"]==work["query"]["reads"],
            "trace and replay coverage")


def bills(name,source,folder,old,rows,prior,order,recovered,saved,meter_bytes):
    live,replay = [load(folder/f) for f in ("live.json","replay.json")]
    snap = f"snapshot_{N}.bin"
    payloads = {"results.jsonl","inserts.npy","snapshots.json","placement.npy",snap}
    require(live["files"].keys()==payloads and
            replay["files"]==dict(live["files"],**{"live.json":digest(folder/"live.json")}) and
            all((r["n"],r["order"],r["queries"])==(N,name,Q) for r in (live,replay)),
            (name,"operation files"))
    checked_files(folder,live["files"],payloads)
    ids = np.load(folder/"placement.npy",allow_pickle=False)
    require(ids.dtype==np.int64 and np.array_equal(ids,order), (name,"new placement"))
    a,b = [np.load(root/"inserts.npy",allow_pickle=False) for root in (source,folder)]
    previous = check_cost(a,old,N)
    work = check_cost(b,rows,N)
    require(previous==prior["work"] and work==replay["work"], (name,"work replay"))
    # Nothing upstream of the base search should observe a different edge.
    fixed = ("level","bound","budget","upper","upper_stops")
    for field in (*fixed,"entry_updates","chain_edges"):
        j = FIELDS.index(field)
        require(np.array_equal(a[:,j],b[:,j]), (name,field,"construction change"))
    require(all(left["Bound"][f]==right["Bound"][f] for left,right in zip(old,rows,strict=True)
                for f in fixed), (name,"upper traversal"))
    snapshot(load(source/"snapshots.json")[-1],recovered,previous,digest(source/snap))
    meta, = load(folder/"snapshots.json")
    snapshot(meta,replay["bounded"],work,live["files"][snap])
    require(saved["extra"]==live["extra"], (name,"reported instrumentation"))
    extra = telemetry(b,live["extra"],meter_bytes)
    build = int(b[:,FIELDS.index("reads")].sum())
    lookups = sum(r["Bound"]["reads"] for r in rows)
    require(build+lookups==work["reads"]==saved["total"]<=work["bound"]==146347134 and
            build==work["insert"]["reads"] and lookups==work["query"]["reads"], (name,"score bill"))
    return dict(build=build,queries=lookups,total=build+lookups,extra=extra,
                trace_scores=replay["bounded"]["trace_scores"],checked_edges=meta["edges"])


def changes(matches,saved):
    after,before = matches["Path"],matches["Bound"]
    counts = dict(gained=len(after-before),lost=len(before-after),retained=len(after&before))
    require(counts==saved,"exchange of original hits")
    return counts


def decide(results,common,gain):
    require(len(results)==4 and len(common["Bound"])==458 and N*Q==122421248, "original controls")
    passed = len(common["Path"])>458 and all(
        r["old"]["Path"]["kept"]>=522 and r["total"]<N*Q for r in results.values())
    return dict(passed=passed,reliable=gain["ci95"][0]>0)


def run(prior,stock,cap,dual,place,out,spec,archive):
    from .edge_gate import verify
    verify(prior,stock,cap,dual,place,out,spec,archive)
    checked_files(prior,PINNED,PINNED)
    base,summary = load(place/"audit.json"),load(out/"summary.json")
    proof = load(out/"qualification.json")
    build = load(out/"cap_build.json")
    geometry = load(out/"geometry.json")
    plans = schedules(dual)
    require(summary["placements"].keys()==proof["replay"].keys()==plans.keys() and
            (summary["seed"],summary["draws"])==(642,20000), "schedule")
    for mode in ("live","replay"):
        doc = load(out/(mode+".json"))
        require(doc["mode"]==mode, "manifest mode")
        checked_files(out,doc["files"],[name+"/"+mode+".json" for name in plans])
    x,cues,flat = inputs(prior)
    panel = load(prior/"panel.json")
    cases = groups(panel)
    paired = intervals(panel)
    results = {}
    by_group = {g:{} for g in cases}
    for name,order in plans.items():
        original = name=="original"
        source = cap if original else place/name
        folder = out/name
        previous = base["placements"][name]
        saved = summary["placements"][name]
        old,rows = endpoint(source,original),endpoint(folder,False)
        ranks = canonical(x,cues,flat,order,old,rows)
        current = results[name] = bills(name,source,folder,old,rows,previous,order,
                                       proof["replay"][name],saved,build["edge"]["instrumentation_bytes"])
        require(current["extra"]["base_arcs"]==geometry[name]["Path"]["total_out"],
                (name,"reciprocal offers and final base edges"))
        for label,indices in cases.items():
            current[label],by_group[label][name] = outcomes(
                panel,indices,label,ranks,saved[label],previous[label],paired)
        current["changes"] = changes(by_group["old"][name],saved["changes"])
    shared,sets = {},{}
    for g,orders in by_group.items():
        shared[g],sets[g] = across(orders,summary["common"][g],base["common"][g])
    old = sets["old"]
    gain = paired(old["Path"],old["Bound"],old["Flat"],summary["gain"])
    delta = changes(old,summary["changes"])
    decision = decide(results,old,gain)
    require(all(summary[k] is v for k,v in decision.items()), ("decisions",decision))
    files = {f:digest(out/f) for f in ("qualification.json","live.json","replay.json",
                                        "geometry.json","summary.json")}
    save(out/"audit.json",dict(files=files,queries=4*Q,placements=results,common=shared,
                              gain=gain,changes=delta,seed=642,draws=20000,**decision))
    print("F642 independent count", [r["old"]["Path"]["kept"] for r in results.values()],
          "shared",len(old["Path"]),delta,gain,decision)


if __name__=="__main__":
    if len(sys.argv)!=9:
        sys.exit("usage: python -m e5_memory.edge_audit PRIOR STOCK CAP DUAL PLACE OUT SPEC ARCHIVE")
    run(*map(Path,sys.argv[1:]))
