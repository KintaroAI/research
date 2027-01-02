"""F663. Independent CPU check of six-bit retrieval and archive accounting.

Validate the six-bit layout directly from the source coordinates. Reconstruct
the expanded CAPG digest from each compact image, replay saved rankings at
their own precision and join to the frozen raw reference by original ID.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from . import cap_cost, quant_audit as original, quant_order_audit as prior
from .audit import require, save
from .dual_audit import placements
from .graph_audit import digest, load
from .growth_audit import inputs
from .place_audit import EXACT, N, Q, groups


ARMS = ("Flat","QFlat","RR","QQ","Four")
CONTRASTS = ("QQ-RR","QQ-QFlat","QFlat-Flat","QQ-Four")
ORDERS = ("original","last","shuffle","half")
SEED,DRAWS = 663,20000
STRIDE = 580
IMAGE = f"snapshot_{N}.bin"
LOCAL = {"cap.so","cap_build.json","placement.npy","six.npz",
         "Quant/inserts.npy","Quant/snapshots.json","Quant/"+IMAGE,
         "QQ/records.json","QQ/Deferred.npz"}


def manifests(out,proof):
    """Check the exact local and aggregate file sets, including all four replays."""
    live = set(proof["files"])|{"qualification.json"}
    require({"cap.so","cap_build.json","keys.npy","six.npz","codec.json","exact.json"}<=live,
            "admitted six-bit inputs")
    live.update(f"{k}/{name}" for k in ORDERS for name in LOCAL|{"live.json"})
    replay = live|{"live.json"}|{f"{k}/{name}" for k in ORDERS for name in
                                 ("replay.json","packed.json","Quant/compact.bin")}
    files = {k:digest(out/k) for k in replay|{"replay.json","summary.json"}}
    for mode,names in (("live",live),("replay",replay)):
        doc = load(out/(mode+".json"))
        require(doc["mode"]==mode and doc["orders"]==list(ORDERS) and doc["queries"]==4*Q and
                set(doc["records"])==set(ORDERS) and doc["seconds"]>0 and
                doc["files"]=={k:files[k] for k in names},(mode,"root manifest"))
        for name in ORDERS:
            item = doc["records"][name]
            require(min(item["seconds"],item["peak_rss"])>0,(name,mode,"worker costs"))
            sub = out/name
            row = load(sub/(mode+".json"))
            labels = LOCAL if mode=="live" else LOCAL|{"live.json"}
            require(row["mode"]==mode and row["order"]==name and row["n"]==N and
                    row["queries"]==Q and row["files"]=={k:files[name+"/"+k] for k in labels}
                    and set(row["build"])=={"Quant"} and set(row["records"])=={"QQ"} and
                    min(row["seconds"],row["setup_seconds"],row["peak_rss"])>0,
                    (name,mode,"placement manifest"))
            current = row["records"]["QQ"]
            require(current["files"]=={k:row["files"][k] for k in LOCAL if k.startswith("QQ/")}
                    and current["snapshot"]==row["files"]["Quant/"+IMAGE] and
                    min(current["seconds"],current["peak_rss"])>0,(name,mode,"trace evidence"))
    for name in ORDERS:
        archive = load(out/name/"packed.json")
        sources = {"cap.so","cap_build.json","Quant/"+IMAGE,"Quant/compact.bin","six.npz","replay.json"}
        require(archive["files"]=={k:files[name+"/"+k] for k in sources} and
                all(archive["files"][k]==files[k] for k in ("cap.so","cap_build.json")),
                (name,"standalone restore"))
    return files


def payload(path,n):
    with np.load(path,allow_pickle=False) as z:
        require(sorted(z.files)==["scale","values"],(path,"payload fields"))
        scale,values = z["scale"],z["values"]
    require(scale.dtype==np.float32 and scale.shape==(n,) and np.isfinite(scale).all() and
            (scale>0).all() and values.dtype==np.uint8 and values.shape==(n,576),
            (path,"six-bit payload"))
    return np.column_stack((scale.view("u1").reshape(n,4),values))


def keys(out,x):
    """Read each 24-bit word as one little-endian integer and divide into base-64 digits."""
    n = len(x)
    packed = payload(out/"six.npz",n)
    bank = np.load(out/"keys.npy",mmap_mode="r",allow_pickle=False)
    require(bank.dtype==np.float32 and bank.flags.c_contiguous and bank.shape==x.shape==(n,768),
            "key layout")
    for start in range(0,n,1024):
        s = slice(start,start+1024)
        block = x[s]
        scale = packed[s,:4].view("<f4")
        limit = np.abs(block).max(1,keepdims=True)
        require(np.array_equal(scale,np.where(limit>0,limit/np.float32(31),1)),
                (start,"six-bit scale"))
        triplets = packed[s,4:].reshape(len(block),-1,3).astype(np.int32)
        base = triplets@np.array([1,256,65536],np.int32)
        unsigned = np.stack([(base//(64**k))%64 for k in range(4)],axis=2).reshape(block.shape)
        signed = np.where(unsigned>=32,unsigned-64,unsigned)
        require(np.min(signed)>=-31 and np.array_equal(signed,np.rint(block/scale)),
                (start,"six-bit signs or rounding"))
        decoded = (signed.astype(np.float32)*scale).astype(np.float64)
        lengths = np.linalg.norm(decoded,axis=1,keepdims=True)
        decoded /= np.where(lengths>0,lengths,1)
        require(decoded.astype(np.float32).tobytes()==bank[s].tobytes(),
                (start,"decoded coordinates"))
    freq = Counter(row.tobytes() for row in packed)
    cos = np.einsum("ij,ij->i",x,bank,dtype=np.float64)
    expected = dict(bytes=packed.nbytes,raw_bytes=x.nbytes,file_bytes=(out/"six.npz").stat().st_size,
                    distinct=len(freq),largest=max(freq.values()),minimum=float(cos.min()),
                    median=float(np.median(cos)),mean=float(cos.mean()))
    report = load(out/"codec.json")
    require(all(report[k]==v for k,v in expected.items()) and report["seconds"]>0,"codec summary")
    return bank,packed


def compact(folder,keys,packed,ledger,stats):
    """Reconstruct the expanded graph hash, preserving every link and cached score byte."""
    path = folder/"Quant/compact.bin"
    with path.open("rb",buffering=1<<20) as f:
        prefix = f.read(32)
        require(prefix[:4]==b"SIX6","compact magic")
        h = sha256(b"CAPG"+prefix[4:])
        for i,row in enumerate(keys):
            require(f.read(STRIDE)==packed[i].tobytes(),(i,"compact payload"))
            h.update(row)
            height = f.read(4)
            level = int.from_bytes(height,"little")
            require(level<=4 and len(height)==4,(i,"compact level"))
            h.update(height)
            for j in range(level+1):
                length = f.read(4)
                d = int.from_bytes(length,"little")
                require(len(length)==4 and d<=(16 if j else 30),(i,"compact degree"))
                h.update(length)
                h.update(f.read(8*d))
        require(not f.read(1) and h.hexdigest()==ledger["sha256"],"expanded graph digest")
    report = load(folder/"packed.json")
    n = len(keys)
    plain,edges = ledger["bytes"],stats["edges"]
    size = plain-(3072-STRIDE)*n
    expected = dict(n=n,edges=edges,packed_bytes=size,expanded_bytes=plain,payload_bytes=STRIDE*n,
                    metadata_bytes=plain-3072*n,cached_distance_bytes=4*edges,expanded_vector_bytes=3072*n,
                    bytes_saved=plain-size,ratio=size/plain,compact_sha256=digest(path),
                    restored_sha256=ledger["sha256"],topology_digest=ledger["topology_digest"],
                    graph_allocated_bytes=stats["allocated_bytes"],graph_scratch_bytes=stats["scratch_bytes"])
    require(path.stat().st_size==size and all(report[k]==v for k,v in expected.items()) and
            all(report[k]>0 for k in ("peak_rss_bytes","rss_before_load","rss_after_load",
                                      "restore_seconds","pack_seconds","load_seconds")),
            "compact round trip")
    return report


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
    weights = np.random.default_rng(SEED).multinomial(43,[1/43]*43,size=DRAWS)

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
        for key in CONTRASTS:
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
        cases = [trials[name][label] for name in ORDERS]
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


def four_bit(folder,order,bank,cues,eligible,old):
    """Independently rerank logged four-bit scores and preserve exact shared identities."""
    reference = load(folder/"replay.json")["records"]["QQ"]["result"]["Deferred"]
    hits,losses,info = prior.traversal(folder/"QQ",order,bank[order],cues,eligible,reference)
    require(all(old["losses"][k]==v for k,v in losses.items()) and
            info["bill"]["reads"]==old["cost"]["QQ"]["reads"],"four-bit replay")
    return hits,info


def trial(name,order,raw,folder,rr_trace,four_root,old,x,bank,table,packed,cues,
          eligible,heights,panel,labels,flat,paired):
    permutation = sha256(order.tobytes()).hexdigest()
    require(order.dtype==np.int64 and np.array_equal(np.sort(order),np.arange(N)),name)
    for container in ([folder] if name=="original" else [folder,raw,four_root]):
        scheduled = np.load(container/"placement.npy",allow_pickle=False)
        require(scheduled.dtype==np.int64 and np.array_equal(order,scheduled),(name,"arrival IDs"))
    data = payload(folder/"six.npz",N)
    require(np.array_equal(data,packed[order]),(name,"six-bit row assignment"))
    ranks = dict(flat)
    diagnostics = dict(order_sha256=permutation)
    costs = {a:prior.work(0,N*Q) for a in flat}
    ledgers,detail = {},{}
    ranks["Four"],diagnostics["Four"] = four_bit(four_root,order,bank,cues,eligible,old)
    for arm in ("RR","QQ"):
        raw_arm = arm=="RR"
        root = raw if raw_arm else folder/"Quant"
        keys = (x if raw_arm else table)[order]
        ledger,stats = prior.construction(root,keys,heights)
        ledgers[arm] = ledger
        timer = expected = None
        if raw_arm:
            require(ledger["reads"]==prior.RR_WRITES[name],(name,"raw write ledger"))
        else:
            detail["pack"] = compact(folder,keys,data,ledger,stats)
            live,replay = prior.binding(name,folder,permutation,ledger,stats)
            require(live["placement_sha256"]==replay["placement_sha256"]==permutation,name)
            timer = live["records"]["QQ"]
            detail["verification_seconds"] = replay["records"]["QQ"]["seconds"]
            expected = replay["records"]["QQ"]["result"]["Deferred"]
        records = rr_trace if raw_arm else folder/"QQ"
        rank,lost,diag = prior.traversal(records,order,keys,cues,eligible,expected)
        ranks[arm] = rank
        diagnostics[arm] = dict(**diag,edges=stats["edges"],allocated_bytes=stats["allocated_bytes"],
                                scratch_bytes=stats["scratch_bytes"],topology=ledger["topology_digest"],
                                worst_case=ledger["totals"]["bound"]+1010*Q,build_ns=ledger["ns"],lost=lost)
        costs[arm] = prior.work(ledger["reads"],diag["bill"]["reads"])
        detail[arm] = prior.details(load(records/"records.json"),ledger,diagnostics[arm],timer)
        del keys
    report,wins = outcomes(panel,labels,ranks)
    hits = wins["old"]
    rates,comparison = paired(hits)
    for arm in ARMS:
        report["old"][arm]["retention"] = rates[arm]
    for arm,ref in (("Flat","Flat"),("RR","RR"),("Four","QQ")):
        require(comparison["ids"][arm]==old["ids"][ref],(name,arm,"F661 identities"))
        for label in labels:
            require(all(v==old[label][ref][k] for k,v in report[label][arm].items() if k!="retention"),
                    (name,arm,label,"F661 group metrics"))
    require(hits["Flat"]==set(eligible) and report["old"]["RR"]["kept"]==prior.RR_RETAINED[name]
            and sorted(lost["absent"]+lost["ranked_out"])==comparison["ids"]["QQ"]["lost"],
            (name,"eligibility or loss partition"))
    inverse = np.argsort(order)
    wrong = {a:sum(target in inverse[ranks[a][i]] for i,target in eligible.items()) for a in ARMS}
    require((name=="original" and all(wrong[a]==report["old"][a]["kept"] for a in ARMS)) or
            (name!="original" and wrong["Flat"]<=.05*580),(name,"wrong address control"))
    diagnostics["untranslated"] = wrong
    raw_bytes = ledgers["RR"]["bytes"]
    size = detail["pack"]["packed_bytes"]
    storage = dict(raw_bytes=raw_bytes,packed_bytes=size,ratio=size/raw_bytes,
                   expanded_bytes=ledgers["QQ"]["bytes"],address_bytes=0 if name=="original" else order.nbytes)
    decision = dict(quality=report["old"]["QQ"]["kept"]>=522,
                    cheaper=costs["QQ"]["total"]<N*Q,smaller=4*size<=raw_bytes)
    report.update(**comparison,cost=costs,storage=storage,decision=decision,passed=all(decision.values()),
                  losses=dict(**lost,**prior.partition(hits)),cutoff_ties=len(diag["ties"]),
                  untranslated=wrong["QQ"])
    return report,wins,diagnostics,detail


def review(source,cap,place,deferred,quant,orders,out,spec):
    from .six_gate import verify

    proof = verify(source,cap,place,deferred,quant,orders,out,spec)
    files = manifests(out,proof)
    summary = load(out/"summary.json")
    require(summary["files"]=={k:files[k] for k in ("qualification.json","live.json","replay.json")},
            "score evidence")
    x,cues,reference = inputs(source)
    old,control = prior.baseline(source,quant,reference)
    previous = load(orders/"audit.json")
    require(previous["passed"] is False and previous["ids"]["RR"]["retained"]==
            load(orders/"qualification.json")["shared"]["RR"],
            "four-bit outcome or RR intersection")
    panel = load(source/"panel.json")
    labels = groups(panel)
    bank = np.load(quant/"keys.npy",mmap_mode="r",allow_pickle=False)
    table,packed = keys(out,x)
    flat,exact = original.exhaustive(reference,load(out/"exact.json"),table,cues)
    require(flat["Flat"]==control["Flat"],"canonical raw reference")
    eligible = {i:panel[i]["support"][0] for i in labels["old"]
                if panel[i]["support"][0] in flat["Flat"][i]}
    require(len(eligible)==580,"eligible old hits")
    scores = intervals(panel,labels["old"])
    plans = placements()
    sizes = np.arange(1,N+1)
    heights = np.minimum(np.fromiter(cap_cost.draws(N),dtype=np.int64),cap_cost.caps(sizes)[1])
    reports,trials,diagnostics,details = {},{},{},{}
    require(set(plans)==set(ORDERS)==set(summary["placements"]),"placement coverage")
    for name in ORDERS:
        raw = cap if name=="original" else place/name
        four = quant if name=="original" else orders/name
        report,wins,diag,detail = trial(name,plans[name],raw,out/name,deferred/"Cheap"/name,
                four,previous["placements"][name],x,bank,table,packed,cues,eligible,heights,
                panel,labels,flat,scores)
        if name=="original":
            require(report["ids"]["Four"]==old["ids"]["QQ"],"F658 identity")
        for k,v in report.items():
            require(summary["placements"][name][k]==v,(name,k,"independent recount"))
        require(summary["diagnostics"][name]==detail,(name,"work or size"))
        reports[name],trials[name],diagnostics[name],details[name] = report,wins,diag,detail
        print(name,"six-bit",report["old"]["QQ"]["kept"],"four-bit",report["old"]["Four"]["kept"],
              "raw",report["old"]["RR"]["kept"],flush=True)
    common,shared = combine(trials)
    rates,paired = scores(shared)
    for a in ARMS:
        common["old"][a]["retention"] = rates[a]
    require(all(paired["ids"][a]==previous["ids"][b] for a,b in
                (("RR","RR"),("Four","QQ"),("Flat","Flat"))) and
            sum(d["RR"]["bill"]["reads"] for d in diagnostics.values())==3773360,
            "F661 common identities or F652 charge")
    decision = {k:all(r["decision"][k] for r in reports.values()) for k in ("quality","cheaper","smaller")}
    details.update(source_jsonl_bytes=(source/"windows.jsonl").stat().st_size,cue_bytes=cues.nbytes,
                   raw_keys=x.nbytes,packed_keys=packed.nbytes,
                   new_scores=sum(r["cost"]["QQ"]["total"] for r in reports.values()))
    checked = dict(common=common,**paired,losses=prior.partition(shared),
                   within_rr=prior.partition(shared,shared["RR"]),diagnostics=details,seed=SEED,
                   draws=DRAWS,decision=decision,passed=all(decision.values()))
    for k,v in checked.items():
        require(summary[k]==v,(k,"independent common score mismatch"))
    require(all(digest(out/f)==h for f,h in files.items()),"evidence changed during audit")
    return dict(**checked,placements=reports,files=files,queries=4*Q,
                verification=dict(placements=diagnostics,retention=rates,six_flat=exact,
                                  rescored=sum(v[a]["bill"]["reads"] for v in diagnostics.values()
                                               for a in ("RR","QQ","Four"))))


def run(source,cap,place,deferred,quant,orders,out,spec):
    audit = review(source,cap,place,deferred,quant,orders,out,spec)
    save(out/"audit.json",audit)
    print("F663 verified",audit["decision"],"passed",audit["passed"],flush=True)
    return audit


if __name__=="__main__":
    if len(sys.argv)!=9:
        sys.exit("usage: python -m e5_memory.six_audit PRIOR CAP PLACE DEFERRED QUANT ORDERS OUT SPEC")
    run(*map(Path,sys.argv[1:]))
