"""F661. Independent CPU replay of frozen four-bit and raw placement evidence.

The insertion order determines local graph ties. Translate to original F624
IDs only after reconstructing each top four. Use the archived F658 exhaustive
scores as a fixed control. No graph is queried or updated by this audit.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from . import cap_cost, quant_audit as original
from .audit import require, save
from .deferred_audit import columns
from .dual_audit import placements
from .graph_audit import PINNED, digest, load
from .growth_audit import addresses, dot, inputs
from .place_audit import EXACT, N, Q, groups

NEW = ("last","shuffle","half")
ALL = ("original",*NEW)
IMAGE = f"snapshot_{N}.bin"
LOCAL = {"cap.so","cap_build.json","placement.npy","nibble.npz",
         "Quant/inserts.npy","Quant/snapshots.json","Quant/"+IMAGE,
         "QQ/records.json","QQ/Deferred.npz"}
ARMS = ("Flat","QFlat","RR","QQ")
F658 = "2905c1e6386a2e1ccbdd3a8fdbbbdc8e72a2ea2abae67e616900e957cc1a034d"
RR_RETAINED = {"original":558,"last":529,"shuffle":539,"half":536}
RR_WRITES = {"original":87094009,"last":86950495,"shuffle":87638360,"half":87511353}


def manifests(out):
    """Verify all nested manifests against bytes, including both native libraries."""
    names = {"qualification.json","cap.so","cap_build.json"}
    names.update(f"{k}/{name}" for k in NEW for name in LOCAL|{"live.json"})
    pinned = {f"{k}/{name}" for k in NEW for name in
              ("replay.json","packed.json","Quant/compact.bin")}
    all_files = names|pinned|{"live.json","replay.json","summary.json"}
    files = {k:digest(out/k) for k in all_files}
    for mode,expected in (("live",names),("replay",names|pinned|{"live.json"})):
        doc = load(out/(mode+".json"))
        require(doc["mode"]==mode and doc["orders"]==list(NEW) and doc["queries"]==3*Q and
                set(doc["records"])==set(NEW) and doc["seconds"]>0 and
                doc["files"]=={k:files[k] for k in expected},(mode,"root manifest"))
        for k in NEW:
            item = doc["records"][k]
            require(item["seconds"]>0 and item["peak_rss"]>0,(k,mode,"worker costs"))
    for name in NEW:
        local = lambda key:files[name+"/"+key]
        for f in ("cap.so","cap_build.json"):
            require(local(f)==files[f],(name,"library changed"))
        for mode,labels in (("live",LOCAL),("replay",LOCAL|{"live.json"})):
            doc = load(out/name/(mode+".json"))
            require(doc["mode"]==mode and doc["order"]==name and doc["n"]==N and
                    doc["queries"]==Q and doc["files"]=={k:local(k) for k in labels} and
                    set(doc["build"])=={"Quant"} and set(doc["records"])=={"QQ"} and
                    min(doc["seconds"],doc["setup_seconds"],doc["peak_rss"])>0,
                    (name,mode,"local manifest"))
            record = doc["records"]["QQ"]
            require(record["files"]=={k:local(k) for k in LOCAL if k.startswith("QQ/")} and
                    record["snapshot"]==local("Quant/"+IMAGE) and
                    min(record["seconds"],record["peak_rss"])>0,(name,mode,"query capture"))
        packed = load(out/name/"packed.json")
        rows = {"cap.so","cap_build.json","Quant/"+IMAGE,"Quant/compact.bin","nibble.npz",
                "replay.json"}
        require(packed["files"]=={k:local(k) for k in rows},(name,"reload provenance"))
    return files


def arrival(name,order,raw,folder,payload):
    require(order.dtype==np.int64 and np.array_equal(np.sort(order),np.arange(N)),
            (name,"insertion permutation"))
    if name!="original":
        for root in (raw,folder):
            copy = np.load(root/"placement.npy",allow_pickle=False)
            require(copy.dtype==np.int64 and np.array_equal(order,copy),(name,"order remap"))
    values = payload[order]
    with np.load(folder/"nibble.npz",allow_pickle=False) as z:
        require(sorted(z.files)==["scale","values"],(name,"Nibble fields"))
        lo,hi = z["scale"],z["values"]
        require(lo.dtype==np.float32 and hi.dtype==np.uint8 and
                lo.shape==(N,) and hi.shape==(N,384) and
                lo.tobytes()==values[:,:4].tobytes() and hi.tobytes()==values[:,4:].tobytes(),
                (name,"packed values changed"))
    return values


def construction(folder,table,heights,payload=None):
    """Recount insertions and read the full paired CAPG/NIB4 byte streams in order."""
    path = folder/IMAGE
    archive = load(folder/"snapshots.json")[-1]
    log = np.load(folder/"inserts.npy",allow_pickle=False)
    require(log.dtype==np.int64 and log.shape==(N,len(cap_cost.FIELDS)),"insert log layout")
    peak = np.maximum.accumulate(heights)
    cap_cost.verify(log,np.arange(1,N+1),heights,np.r_[0,peak[:-1]],True)
    totals = dict(zip(cap_cost.FIELDS,log.sum(0).tolist(),strict=True))
    edges = totals["edge_writes"]-totals["evicted"]
    overhead = 32+8*N+4*totals["level"]+8*edges
    plain = overhead+3072*N
    stamp = digest(path)
    stats = dict(n=N,capacity=N,seed=624,level=int(peak[-1]),entry=int(np.argmax(heights)),
                 edges=edges,chain_edges=2*(N-1),size_bytes=plain,
                 allocated_bytes=5264+3849*N,scratch_bytes=5120+N)
    require(archive["sha256"]==stamp and plain==path.stat().st_size==archive["bytes"] and
            all(archive[k]==v for k,v in stats.items()) and
            totals["bound"]==145403794 and totals["chain_edges"]==stats["chain_edges"],
            (folder,"insert or graph dimensions"))
    if payload is None:
        topology = original.snapshot(path,table,heights,edges)
    else:
        compact = folder/"compact.bin"
        with compact.open("rb",buffering=1<<20) as stream:
            topology = original.snapshot(path,table,heights,edges,stream,payload)
        small = overhead+388*N
        packed = load(folder.parent/"packed.json")
        expected = dict(n=N,edges=edges,packed_bytes=small,expanded_bytes=plain,payload_bytes=388*N,
                        metadata_bytes=overhead,cached_distance_bytes=4*edges,expanded_vector_bytes=3072*N,
                        bytes_saved=2684*N,ratio=small/plain,compact_sha256=digest(compact),
                        restored_sha256=stamp,topology_digest=topology,
                        graph_allocated_bytes=stats["allocated_bytes"],graph_scratch_bytes=stats["scratch_bytes"])
        require(compact.stat().st_size==small and all(packed[k]==v for k,v in expected.items()) and
                all(packed[k]>0 for k in ("peak_rss_bytes","rss_before_load","rss_after_load",
                                          "restore_seconds","pack_seconds","load_seconds")),
                "standalone image round trip")
    ledger = dict(n=N,reads=totals["reads"],ns=totals["ns"],bytes=plain,
                  totals=totals,sha256=stamp,inserts_sha256=digest(folder/"inserts.npy"),
                  topology_digest=topology,keys_sha256=sha256(table).hexdigest())
    return ledger,stats


def binding(name,folder,permutation,ledger,stats):
    def validate(info,audit):
        require(all(info[k]==x for k,x in stats.items()) and audit["n"]==audit["reachable"]==N and
                audit["checked"]==audit["edges"]==stats["edges"] and audit["level"]==stats["level"] and
                audit["chain_edges"]==2*(N-1) and audit["max_base_degree"]<=32 and
                audit["max_upper_degree"]<=16 and audit["ns"]>0,(name,"native graph checks"))
    live,replay = (load(folder/f) for f in ("live.json","replay.json"))
    for doc in (live,replay):
        if name!="original":
            require(doc["placement_sha256"]==permutation,(name,"arrival ID hash"))
        build = doc["build"]["Quant"]
        require(all(build[k]==v for k,v in ledger.items()),(name,"construction counters"))
        validate(build["stats"],build["audit"])
    info = live["records"]["QQ"]["result"]
    require(info["source_sha256"]==info["expanded_sha256"]==ledger["sha256"] and
            info["build_keys_sha256"]==info["score_keys_sha256"]==ledger["keys_sha256"] and
            info["queries"]==Q and info["build_rows"]==info["expanded_rows"]==N and
            info["expanded_vector_bytes"]==3072*N and info["topology_digest"]==ledger["topology_digest"]
            and info["refresh_scores"]==info["temporary_bytes"]==0,(name,"changed lookup bank"))
    for k in ("loaded_audit","construction_audit"):
        validate(info["stats"],info[k])
    return live,replay


def traversal(folder,order,table,cues,eligible,bill=None):
    """Recompute each saved dot product and sensitivity to position-based ties."""
    rows = load(folder/"records.json")
    require([r["i"] for r in rows]==list(range(Q)),(folder,"request coverage"))
    trace = columns(folder/"Deferred.npz")
    counters = ("reads","upper","base","upper_stops","base_stops","expansions","edge_reads",
                "visit_reads","visit_writes","visit_resets","queue_checks","queue_writes")

    def verify(i):
        levels,ids,ds,events = original.section(trace,i)
        record = rows[i]["Deferred"]
        answer,extra = record["answer"],record["extra"]
        boundary = original.charge(answer,extra,levels,ids,events)
        require(original.measure(table[ids],cues[i]).tobytes()==ds.tobytes(),
                (folder,i,"distance or key order"))
        u = answer["upper"]
        local = ids[u:]
        base = order[local]
        rank,values,tie = original.ordered(local,ds[u:])
        require(addresses(rank,N,4) and rank==answer["ranking"] and values==answer["distances"] and
                original.ordered(ids[u:boundary],ds[u:boundary])[0]==rows[i]["semantic"],
                (folder,i,"final or semantic top four"))
        hits = order[rank].tolist()
        canonical = original.ordered(base,ds[u:])[0]
        error = float(max(abs(1.-dot(table[rank],cues[i])-values)))
        target = eligible.get(i)
        loss = None
        if target is not None and target not in hits:
            loss = "ranked_out" if target in base else "absent"
        return hits,canonical,tie,error,len(np.unique(ids)),loss

    ranks,cutoff,changed,switched = [],[],[],[]
    losses = dict(absent=[],ranked_out=[])
    counts = Counter()
    maximum = 0.
    peak = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,(hits,canonical,tie,error,distinct,loss) in enumerate(pool.map(verify,range(Q))):
            ranks.append(hits)
            if tie:
                cutoff.append(i)
            if set(hits)!=set(canonical):
                require(tie,(i,"top four changed without cutoff tie"))
                changed.append(i)
                if i in eligible and (eligible[i] in hits)!=(eligible[i] in canonical):
                    switched.append(i)
            if loss is not None:
                losses[loss].append(i)
            record = rows[i]["Deferred"]
            w,x = record["answer"],record["extra"]
            counts.update({k:w[k] for k in counters})
            counts.update({k:v for k,v in x.items() if k!="fifo_peak"})
            counts.update(queries=1,distinct=distinct,rescued=int(x["rescues"]>0),
                          underfilled=int(w["reads"]<1010))
            maximum = max(maximum,error)
            peak = max(peak,x["fifo_peak"])
    counts.update(max_error=maximum,max_fifo_peak=peak,
                  unpacked_bytes=sum(v.nbytes for v in trace),
                  packed_bytes=(folder/"Deferred.npz").stat().st_size)
    require(maximum<=2.e-6 and (bill is None or dict(counts)==bill),(folder,"lookup bill"))
    # A placement is allowed to break a graph-score tie differently. Keep
    # the local decision and separately expose any effect on the old hits.
    gain = [i for i in switched if eligible[i] not in ranks[i]]
    loss = [i for i in switched if eligible[i] in ranks[i]]
    return ranks,losses,dict(bill=dict(counts),ties=cutoff,changed_sets=changed,changed_old=switched,
                             canonical_gains=gain,canonical_losses=loss)


def outcomes(panel,labels,ranks):
    """Join by original query ID. Every named source must occur in the four answers."""
    reports,wins = {},{}
    for label,keys in labels.items():
        support = {i:set(panel[i]["support"]) for i in keys}
        report = reports[label] = dict(queries=len(keys))
        hits = wins[label] = {}
        for a in ARMS:
            offered = {i:set(ranks[a][i]) for i in keys}
            found = hits[a] = {i for i in keys if support[i]<=offered[i]}
            exact = hits["Flat"]
            overlap = [len(offered[i].intersection(ranks["Flat"][i])) for i in keys]
            report[a] = dict(all=len(found),any=sum(bool(offered[i]&support[i]) for i in keys),
                             kept=len(found&exact),gained=len(found-exact),lost=len(exact-found),
                             distinct=len({j for i in found for j in support[i]}),
                             overlap=sum(overlap),same_set=overlap.count(4),
                             same_first=sum(ranks[a][i][0]==ranks["Flat"][i][0] for i in keys),
                             same_order=sum(ranks[a][i]==ranks["Flat"][i] for i in keys))
        require(len(hits["Flat"])==EXACT[label],(label,"changed exact denominator"))
    return reports,wins


def intervals(panel,old):
    articles = sorted({panel[i]["article"] for i in old})
    require(len(articles)==43 and len(old)==638,"old article population")
    weights = np.random.default_rng(661).multinomial(43,[1/43]*43,size=20000)

    def grouped(indices):
        histogram = Counter(panel[i]["article"] for i in indices)
        return weights@np.asarray([histogram[x] for x in articles])

    def paired(hits):
        base = hits["Flat"]
        require(len(base)==580,"exact denominator")
        retained = {a:h&base for a,h in hits.items()}
        draws = {a:grouped(ids) for a,ids in retained.items()}
        require(draws["Flat"].min()>0,"empty article sample")

        def interval(a,b=None):
            net = len(retained[a])-(0 if b is None else len(retained[b]))
            diff = draws[a]-(0 if b is None else draws[b])
            ci = np.percentile(diff/draws["Flat"],[2.5,97.5])
            return dict(articles=43,point=net/580,ci95=ci.tolist())

        ids = {a:dict(retained=sorted(retained[a]),gained=sorted(h-base),lost=sorted(base-h))
               for a,h in hits.items()}
        changes,effects = {},{}
        for key in ("QQ-RR","QQ-QFlat","QFlat-Flat"):
            a,b = key.split("-")
            effects[key] = interval(a,b)
            changes[key] = dict(gained=sorted(retained[a]-retained[b]),
                                lost=sorted(retained[b]-retained[a]),
                                common=sorted(retained[a]&retained[b]))
        return {a:interval(a) for a in ARMS},dict(ids=ids,changes=changes,effects=effects)
    return paired


def combine(trials):
    """Distinguish an annotated hit shared by all orders from its exact-hit subset."""
    result,wins = {},{}
    for label in trials["original"]:
        cases = [trials[name][label] for name in ALL]
        exact = cases[0]["Flat"]
        require(all(s["Flat"]==exact and s["QFlat"]==cases[0]["QFlat"] for s in cases),
                (label,"exhaustive control drift"))
        items = result[label] = {}
        won = wins[label] = {}
        for a in ARMS:
            groups = [v[a] for v in cases]
            shared = won[a] = set.intersection(*groups)
            count = Counter(sum(i in s for s in groups) for i in exact)
            hist = [count[i] for i in range(5)]
            items[a] = dict(all=len(shared),kept=hist[4],union=len(exact)-hist[0],hist=hist)
    require(result["old"]["RR"]["kept"]==493,"F652 common exact witnesses")
    return result,wins["old"]


def partition(hits,selected=None):
    lost = hits["Flat"]-hits["QQ"]
    if selected is not None:
        lost &= selected
    return dict(qflat_hit=sorted(lost&hits["QFlat"]),qflat_miss=sorted(lost-hits["QFlat"]))


def baseline(prior,quant,reference):
    require(all(digest(prior/k)==v for k,v in PINNED.items()),"F624 evidence")
    require(digest(quant/"audit.json")==F658,"F658 audit")
    old = load(quant/"audit.json")
    evidence = old["files"]
    names = {"keys.npy","nibble.npz","codec.json","exact.json","live.json","replay.json",
             "Quant/inserts.npy","Quant/snapshots.json","Quant/"+IMAGE,"Quant/compact.bin",
             "QQ/records.json","QQ/Deferred.npz","packed.json"}
    require(all(digest(quant/k)==evidence[k] for k in names) and old["passed"] is True and
            old["diagnostic"]["QFlat"]==dict(reads=Q*N,top4_ties=0,cutoff_ties=0),
            "F658 evidence or unresolved QFlat tie")
    scanned = load(quant/"exact.json")
    ranks = {}
    for a in ("Flat","QFlat"):
        rr = ranks[a] = scanned[a]["ranking"]
        require(len(rr)==Q and all(addresses(v,N,4) for v in rr) and scanned[a]["reads"]==N*Q,
                (a,"frozen exhaustive coverage"))
    require(ranks["Flat"]==[reference[N,i]["Flat"]["ranking"] for i in range(Q)],
            "F624 exhaustive scores")
    return old,ranks


def work(build,reads):
    return dict(queries=Q,build=build,reads=reads,total=build+reads)


def details(rows,ledger,diagnostic,timer=None):
    def stats(key):
        values = [r["Deferred"]["answer"][key] for r in rows]
        p50,p95 = np.quantile(values,[.5,.95]).tolist()
        return dict(total=sum(values),max=max(values),mean=sum(values)/len(values),p50=p50,p95=p95)
    reads = dict(stats("reads"),ns=stats("ns"))
    item = dict(writes=ledger["totals"],queries=reads,rescues=diagnostic["bill"]["rescues"])
    item.update({k:diagnostic[k] for k in ("worst_case","allocated_bytes","scratch_bytes","edges")})
    if timer is not None:
        charge = ledger["reads"]+reads["total"]
        rescued = [i for i,r in enumerate(rows) if r["Deferred"]["extra"]["rescues"]]
        trace = dict(diagnostic["bill"],build=ledger["reads"],refresh=0,build_plus_queries=charge,
                     total=charge,cutoff_ties=len(diagnostic["ties"]),rescue_ids=rescued,
                     lookup=reads,edges=stats("edge_reads"),temporary_bytes=0,
                     seconds=timer["seconds"],peak_rss=timer["peak_rss"])
        for k in ("refresh_seconds","setup_seconds"):
            trace[k] = timer["result"][k]
        item["trace"] = trace
    return item


def condition(name,order,raw,folder,trace,x,table,payload,cues,eligible,heights,panel,labels,flat,paired):
    permutation = sha256(order.tobytes()).hexdigest()
    packed = arrival(name,order,raw,folder,payload)
    ranks = dict(flat)
    diagnostics = dict(order_sha256=permutation)
    costs = {a:work(0,N*Q) for a in flat}
    ledgers,detail = {},{}
    for a in ("RR","QQ"):
        root = raw if a=="RR" else folder/"Quant"
        source = x if a=="RR" else table
        bank = source if name=="original" else source[order]
        log,stats = construction(root,bank,heights,None if a=="RR" else packed)
        ledgers[a] = log
        expected = None
        if a=="RR":
            require(log["reads"]==RR_WRITES[name],(name,"F639 or F640 insertion work"))
        else:
            live,replay = binding(name,folder,permutation,log,stats)
            expected = replay["records"]["QQ"]["result"]["Deferred"]
        record = trace if a=="RR" else folder/"QQ"
        ranks[a],lost,diag = traversal(record,order,bank,cues,eligible,expected)
        diagnostics[a] = dict(**diag,edges=stats["edges"],allocated_bytes=stats["allocated_bytes"],
                             scratch_bytes=stats["scratch_bytes"],topology=log["topology_digest"],
                             worst_case=log["totals"]["bound"]+1010*Q,
                             build_ns=log["ns"],lost=lost)
        costs[a] = work(log["reads"],diag["bill"]["reads"])
        timer = live["records"]["QQ"] if a=="QQ" else None
        detail[a] = details(load(record/"records.json"),log,diagnostics[a],timer)
        del bank
    report,wins = outcomes(panel,labels,ranks)
    hits = wins["old"]
    rates,contrasts = paired(hits)
    for a in ARMS:
        report["old"][a]["retention"] = rates[a]
    require(hits["Flat"]==set(eligible) and report["old"]["RR"]["kept"]==RR_RETAINED[name] and
            sorted(lost["absent"]+lost["ranked_out"])==contrasts["ids"]["QQ"]["lost"],
            (name,"old identity or lost-target partition"))
    inverse = np.argsort(order)
    wrong = {a:sum(target in inverse[ranks[a][i]] for i,target in eligible.items()) for a in ARMS}
    require((name=="original" and all(wrong[a]==report["old"][a]["kept"] for a in ARMS)) or
            (name!="original" and wrong["Flat"]<=.05*580),(name,"address control"))
    raw_bytes,expanded = (ledgers[a]["bytes"] for a in ("RR","QQ"))
    compact = expanded-2684*N
    storage = dict(raw_bytes=raw_bytes,packed_bytes=compact,ratio=compact/raw_bytes,
                   expanded_bytes=expanded,address_bytes=0 if name=="original" else order.nbytes)
    decision = dict(quality=report["old"]["QQ"]["kept"]>=522,
                    cheaper=costs["QQ"]["total"]<N*Q,smaller=compact*4<=raw_bytes)
    report.update(**contrasts,cost=costs,storage=storage,decision=decision,passed=all(decision.values()),
                  losses=dict(**lost,**partition(hits)),cutoff_ties=len(diag["ties"]),
                  untranslated=wrong["QQ"])
    diagnostics["untranslated"] = wrong
    detail.update(pack=load(folder/"packed.json"),verification_seconds=replay["records"]["QQ"]["seconds"])
    return report,wins,diagnostics,detail


def review(prior,cap,place,deferred,quant,out,spec):
    from .quant_order_gate import verify
    proof = verify(prior,cap,place,deferred,quant,out,spec)
    files = manifests(out)
    summary = load(out/"summary.json")
    require(summary["files"]=={k:files[k] for k in ("qualification.json","live.json","replay.json")},
            "score inputs")
    x,cues,reference = inputs(prior)
    old,flat = baseline(prior,quant,reference)
    table,payload = original.keys(quant,x,load(quant/"codec.json"))
    panel = load(prior/"panel.json")
    labels = groups(panel)
    eligible = {i:panel[i]["support"][0] for i in labels["old"]
                if panel[i]["support"][0] in flat["Flat"][i]}
    require(len(eligible)==580 and proof["initial"]==load(quant/"qualification.json")["initial"] and
            proof["raw_calls"]==3773360,"admission or denominator drift")
    scores = intervals(panel,labels["old"])
    plans = placements()
    sizes = np.arange(1,N+1)
    heights = np.minimum(np.fromiter(cap_cost.draws(N),dtype=np.int64),cap_cost.caps(sizes)[1])
    reports,trials,diagnostics,detail = {},{},{},{}
    require(set(plans)==set(ALL)==set(summary["placements"]),"placement coverage")
    for name in ALL:
        raw = cap if name=="original" else place/name
        folder = quant if name=="original" else out/name
        trace = deferred/"Cheap"/name
        r,w,d,detail[name] = condition(name,plans[name],raw,folder,trace,x,table,payload,cues,
                                     eligible,heights,panel,labels,flat,scores)
        if name=="original":
            require(all(r["ids"][a]==old["ids"][a] for a in ARMS) and
                    r["storage"]["packed_bytes"]==71821912 and r["cost"]["QQ"]["total"]==89126917 and
                    all(r["losses"][k]==v for k,v in old["losses"]["QQ"].items()),
                    "F658 original identities, work or storage")
        else:
            require(d["untranslated"]["Flat"]==proof["damaged"][name],(name,"displaced IDs"))
        reports[name],trials[name],diagnostics[name] = r,w,d
        saved = summary["placements"][name]
        for k,v in r.items():
            require(saved[k]==v,(name,k,"independent score mismatch"))
        for k,v in detail[name].items():
            require(summary["diagnostics"][name][k]==v,(name,k,"work diagnostics"))
        print(name,"retained",r["old"]["QQ"]["kept"],"RR",r["old"]["RR"]["kept"],
              "QQ graph ties",len(d["QQ"]["ties"]),flush=True)
    common,shared = combine(trials)
    rates,paired = scores(shared)
    for a in ARMS:
        common["old"][a]["retention"] = rates[a]
    require(paired["ids"]["RR"]["retained"]==proof["shared"]["RR"] and
            sum(d["RR"]["bill"]["reads"] for d in diagnostics.values())==proof["raw_calls"],
            "common identities or raw calls")
    decision = {k:all(r["decision"][k] for r in reports.values()) for k in ("quality","cheaper","smaller")}
    detail.update(source_jsonl_bytes=(prior/"windows.jsonl").stat().st_size,cue_bytes=cues.nbytes,
                  raw_keys=x.nbytes,packed_keys=payload.nbytes,
                  new_scores=sum(reports[k]["cost"]["QQ"]["total"] for k in NEW))
    checked = dict(common=common,**paired,losses=partition(shared),within_rr=partition(shared,shared["RR"]),
                   diagnostics=detail,seed=661,draws=20000,decision=decision,passed=all(decision.values()))
    for k,v in checked.items():
        require(summary[k]==v,(k,"independent common score mismatch"))
    require(all(digest(out/f)==h for f,h in files.items()),"evidence changed during replay")
    audit = dict(**checked,placements=reports,files=files,queries=3*Q,
                 verification=dict(placements=diagnostics,retention=rates,
                                   original_qflat=old["diagnostic"]["QFlat"],
                                   source_bytes=(prior/"windows.jsonl").stat().st_size,cues=cues.nbytes,
                                   rescored=sum(v[a]["bill"]["reads"] for v in diagnostics.values()
                                                for a in ("RR","QQ"))))
    return audit


def run(prior,cap,place,deferred,quant,out,spec):
    audit = review(prior,cap,place,deferred,quant,out,spec)
    save(out/"audit.json",audit)
    print("F661 verified",audit["decision"],"passed",audit["passed"],flush=True)
    return audit


if __name__=="__main__":
    if len(sys.argv)!=8:
        sys.exit("usage: python -m e5_memory.quant_order_audit PRIOR CAP PLACE DEFERRED QUANT OUT SPEC")
    run(*map(Path,sys.argv[1:]))
