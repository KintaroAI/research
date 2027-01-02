"""Independent CPU checks for F658 using archived rankings, graph images and call logs.

No graph is queried here. Replay already checks the links and queue events.
Reconstruct each ranking, work ledger and eligibility set directly from the
traces. Score the complete QFlat table independently. All scores in this
file, including the opposite-precision comparisons, are diagnostic.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import struct
import sys

import numpy as np

from . import cap_cost
from .audit import require, save
from .deferred_audit import columns
from .graph_audit import PINNED, digest, load
from .growth_audit import addresses, dot, inputs
from .place_audit import EXACT, N, Q, groups


GRAPHS = ("RR","RQ","QR","QQ")
METHODS = ("Flat","QFlat",*GRAPHS)
CONTRASTS = ("QQ-RR","RQ-RR","QR-RR","QQ-QR","QQ-RQ","QFlat-Flat")
NAMES = {"R":"Raw","Q":"Quant"}
IMAGE = f"snapshot_{N}.bin"
RAW = "be30d28b2c7aee41febbe76ada07d8a72909d8d96f8bbee3d8cc762c078e3eb3"
BASELINE = dict(old=559,newer=138,two=12,three=1,four=0)
TRACES = {f"{a}/{f}" for a in GRAPHS for f in ("records.json","Deferred.npz")}
BUDGET = 1010


def files_and_pins(prior,out,proof,summary,live,replay,packed):
    require(all(digest(prior/f)==h for f,h in PINNED.items()),"F624 inputs")
    choices = TRACES|{"keys.npy","Quant/inserts.npy","Quant/snapshots.json","Quant/"+IMAGE}
    require(live["mode"]=="live" and replay["mode"]=="replay" and
            set(live["files"])==choices and set(replay["files"])==choices|{"live.json"} and
            set(packed["files"])=={"cap.so","cap_build.json","Quant/"+IMAGE,"Quant/compact.bin",
                                   "nibble.npz","replay.json"},"frozen output coverage")
    core = {"qualification.json","exact.json","live.json","replay.json","packed.json","codec.json"}
    require(core<=set(summary["files"]) and {"keys.npy","nibble.npz","codec.json","exact.json"}
            <=set(proof["files"]),"score evidence")
    evidence = [d["files"] for d in (proof,summary,live,replay,packed)]
    files = {k:digest(out/k) for k in {"summary.json"}.union(*evidence)}
    for manifest in evidence:
        require(all(files[k]==v for k,v in manifest.items()),"changed evidence")
    for run in (live,replay):
        require(set(run["records"])==set(GRAPHS) and set(run["build"])==set(NAMES.values()),
                "missing build or query cell")
        for arm,r in run["records"].items():
            require(r["files"]=={k:files[k] for k in TRACES if k.startswith(arm+"/")} and
                    r["snapshot"]==run["build"][NAMES[arm[0]]]["sha256"],(arm,"worker files"))
    return files


def keys(out,x,saved):
    """Unpack via signed shifts. Normalize the float32 products in float64."""
    table = np.load(out/"keys.npy",mmap_mode="r",allow_pickle=False)
    with np.load(out/"nibble.npz",allow_pickle=False) as z:
        require(sorted(z.files)==["scale","values"],"Nibble dictionary or fields")
        scale,values = z["scale"],z["values"]
    require(table.shape==x.shape==(N,768) and table.dtype==scale.dtype==np.float32 and
            values.shape==(N,384) and values.dtype==np.uint8 and scale.shape==(N,) and
            table.flags.c_contiguous,"decoded or packed layout")
    for start in range(0,N,1024):
        s = slice(start,start+1024)
        unit = scale[s,None]
        require(np.array_equal(unit[:,0],np.abs(x[s]).max(1)/np.float32(7)) and
                np.all(unit>0),"per-key scale")
        lo = (values[s]<<4).view(np.int8)>>4
        hi = values[s].view(np.int8)>>4
        signed = np.stack((lo,hi),axis=2).reshape(len(unit),768)
        require(np.array_equal(np.rint(x[s]/unit),signed) and signed.min()>=-7,"Nibble rounding")
        y = np.multiply(signed,unit,dtype=np.float32).astype(np.float64)
        y /= np.linalg.norm(y,axis=1)[:,None]
        require(y.astype(np.float32).tobytes()==table[s].tobytes(),"reconstructed key bits")
    # Match serialized order. Including scales prevents false collision reports.
    payload = np.column_stack((scale.view("u1").reshape(-1,4),values))
    counts = Counter(row.tobytes() for row in payload)
    cos = np.einsum("ij,ij->i",table,x,dtype=np.float64)
    check = dict(minimum=float(cos.min()),median=float(np.median(cos)),mean=float(cos.mean()),
                 distinct=len(counts),largest=max(counts.values()),bytes=payload.nbytes,
                 raw_bytes=x.nbytes,file_bytes=(out/"nibble.npz").stat().st_size)
    require(all(saved[k]==v for k,v in check.items()) and saved["seconds"]>0,"codec summary")
    return table,payload


def exhaustive(reference,flat,quant,cues):
    """Stable full sort in arrival order using F624's float64 reduction."""
    require(set(flat)=={"Flat","QFlat"} and all(item["reads"]==N*Q and item["seconds"]>0
            and len(item["ranking"])==Q and all(addresses(row,N,4) for row in item["ranking"])
            for item in flat.values()),"exhaustive coverage")
    ranks = {k:item["ranking"] for k,item in flat.items()}
    require(ranks["Flat"]==[reference[N,i]["Flat"]["ranking"] for i in range(Q)],"F624 exact order")

    def verify(i):
        scores = dot(quant,cues[i])
        sorted_ids = np.argsort(-scores,kind="stable")[:5]
        require(sorted_ids[:4].tolist()==ranks["QFlat"][i],(i,"quantized full ranking"))
        d = np.diff(scores[sorted_ids])
        return bool((d[:3]==0).any()),bool(d[-1]==0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        top,cut = zip(*pool.map(verify,range(Q)),strict=True)
    return ranks,dict(reads=N*Q,top4_ties=sum(top),cutoff_ties=sum(cut))


def snapshot(path,table,heights,edges,packed=None,payload=None):
    """Read CAPG and NIB4 in lockstep. Only the magic and vector fields may differ."""
    n = len(table)
    h = struct.Struct("<4s5IQ")
    entry = int(np.argmax(heights))
    layers = int(heights[entry])+1
    expected = h.pack(b"CAPG",1,n,624,layers,entry,edges)
    signature = sha256(expected)
    seen = 0
    with path.open("rb",buffering=1<<20) as src:
        require(src.read(h.size)==expected,"CAPG header")
        if packed:
            require(packed.read(h.size)==b"NIB4"+expected[4:],"NIB4 header")
        for i,level in enumerate(heights):
            require(src.read(3072)==table[i].tobytes(),(i,"CAPG row"))
            if packed:
                require(packed.read(388)==payload[i].tobytes(),(i,"NIB4 row"))
            parts = bytearray(src.read(4))
            require(parts==struct.pack("<I",level),(i,"height schedule"))
            signature.update(parts)
            for depth in range(level+1):
                size = src.read(4)
                degree, = struct.unpack("<I",size)
                require(degree<=(16 if depth else 30),(i,"degree"))
                links = src.read(8*degree)
                require(len(links)==8*degree,"truncated links")
                parts.extend(size)
                parts.extend(links)
                signature.update(size)
                signature.update(np.frombuffer(links,"<u4")[::2].tobytes())
                seen += degree
            if packed:
                require(packed.read(len(parts))==parts,(i,"NIB4 links or cached distances"))
        require(edges==seen and not src.read(1) and (not packed or not packed.read(1)),"snapshot end")
    return signature.hexdigest()


def construction(cap,out,banks,payload,live,replay,packed):
    sizes = np.arange(1,N+1)
    heights = np.minimum(np.fromiter(cap_cost.draws(N),dtype=np.int64),cap_cost.caps(sizes)[1])
    peak = np.maximum.accumulate(heights)
    end = {k:sha256(v).hexdigest() for k,v in banks.items()}
    result = {}
    for a,folder in (("R",cap),("Q",out/"Quant")):
        table = np.load(folder/"inserts.npy",allow_pickle=False)
        require(table.dtype==np.int64 and table.shape==(N,len(cap_cost.FIELDS)),(a,"insert schema"))
        cap_cost.verify(table,sizes,heights,np.r_[0,peak[:-1]],True)
        totals = dict(zip(cap_cost.FIELDS,table.sum(0).tolist(),strict=True))
        edges = totals["edge_writes"]-totals["evicted"]
        meta = 32+8*N+4*totals["level"]+8*edges
        path = folder/IMAGE
        stamp = digest(path)
        record = load(folder/"snapshots.json")[-1]
        require(record["sha256"]==stamp and record["bytes"]==path.stat().st_size==meta+3072*N and
                totals["bound"]==145403794 and totals["chain_edges"]==2*(N-1),"image or insert bill")
        if a=="R":
            require(stamp==RAW and record["bytes"]==423575600 and totals["reads"]==87094009,"F639")
            topology = snapshot(path,banks[a],heights,edges)
        else:
            compact = folder/"compact.bin"
            with compact.open("rb",buffering=1<<20) as stream:
                topology = snapshot(path,banks[a],heights,edges,stream,payload)
            plain,small = record["bytes"],compact.stat().st_size
            expected = dict(n=N,edges=edges,packed_bytes=small,expanded_bytes=plain,payload_bytes=388*N,
                            metadata_bytes=meta,cached_distance_bytes=4*edges,expanded_vector_bytes=3072*N,
                            bytes_saved=2684*N,ratio=small/plain,compact_sha256=digest(compact),
                            restored_sha256=stamp,topology_digest=topology,
                            graph_allocated_bytes=5264+3849*N,graph_scratch_bytes=5120+N)
            require(small==meta+388*N and all(packed[k]==v for k,v in expected.items()) and
                    all(packed[k]>0 for k in ("peak_rss_bytes","rss_before_load","rss_after_load",
                                              "restore_seconds","pack_seconds","load_seconds")),
                    "independent packed size or round trip")
        stats = dict(n=N,capacity=N,seed=624,level=int(peak[-1]),entry=int(np.argmax(heights)),
                     edges=edges,chain_edges=2*(N-1),size_bytes=record["bytes"],
                     allocated_bytes=5264+3849*N,scratch_bytes=5120+N)
        require(all(record[k]==v for k,v in stats.items()),(a,"native dimensions"))
        ledger = dict(n=N,reads=totals["reads"],ns=totals["ns"],bytes=record["bytes"],
                      totals=totals,sha256=stamp,inserts_sha256=digest(folder/"inserts.npy"),
                      topology_digest=topology,keys_sha256=end[a])
        def validate(v,audit):
            require(all(v[k]==x for k,x in stats.items()) and audit["n"]==audit["reachable"]==N and
                    audit["checked"]==audit["edges"]==edges and audit["level"]==stats["level"] and
                    audit["chain_edges"]==2*(N-1) and audit["max_base_degree"]<=32 and
                    audit["max_upper_degree"]<=16 and audit["ns"]>0,(a,"cache and edge audit"))
        for doc in (live,replay):
            build = doc["build"][NAMES[a]]
            require(all(build[k]==v for k,v in ledger.items()),(a,"ledger"))
            validate(build["stats"],build["audit"])
        for b in "RQ":
            cell = live["records"][a+b]["result"]
            cross = a!=b
            require(cell["queries"]==Q and cell["source_sha256"]==stamp and
                    (cell["expanded_sha256"]!=stamp)==cross and cell["topology_digest"]==topology and
                    cell["build_keys_sha256"]==end[a] and cell["score_keys_sha256"]==end[b] and
                    cell["build_rows"]==cell["expanded_rows"]==N and
                    cell["expanded_vector_bytes"]==3072*N and cell["refresh_scores"]==edges*cross and
                    cell["temporary_bytes"]==record["bytes"]*cross,(a+b,"crossed graph binding"))
            for key in ("construction_audit","loaded_audit"):
                validate(cell["stats"],cell[key])
        result[a] = dict(**ledger,edges=edges)
    return result


def measure(vectors,cue):
    """Native score in eight float32 lanes, no fused multiply-add."""
    lanes = np.multiply(vectors,cue).reshape(len(vectors),96,8)
    np.cumsum(lanes,axis=1,out=lanes)
    acc = lanes[:,-1,0].copy()
    for i in range(1,8):
        acc += lanes[:,-1,i]
    return np.float32(1)-acc


def ordered(ids,d):
    idx = np.argsort(ids)
    five = idx[np.argsort(d[idx],kind="stable")[:5]]
    return ids[five[:4]].tolist(),d[five[:4]].tolist(),int(len(five)==5 and d[five[3]]==d[five[4]])


def section(trace,i):
    s = slice(*trace[0][i:i+2])
    return tuple(a[s] for a in trace[1:])


def charge(w,x,levels,ids,events):
    """Recount read, write, edge and FIFO charges, including failed attempts."""
    require(set(w)=={*cap_cost.FIELDS,"ranking","distances"} and
            all(type(w[k]) is int and w[k]>=0 for k in cap_cost.FIELDS) and
            all(type(v) is int and v>=0 for v in x.values()) and w["ns"]>0 and
            not any(w[k] for k in ("repair","repair_stops","cache_reads","offers","accepted",
                    "evicted","chain_edges","entry_updates","edge_writes","bytes_written")),
            "lookup was not read only")
    upper = int(np.count_nonzero(levels))
    base = len(ids)-upper
    require(w["reads"]==len(ids)<=w["budget"]==w["bound"]==BUDGET and
            w["upper"]==upper and w["base"]==base>=32 and
            set(levels[:upper])==set(range(1,w["level"]+1)) and np.all(np.diff(levels)<=0) and
            all(np.sum(levels==k)<=64 for k in range(1,w["level"]+1)) and
            np.all(events[:upper]==-1) and len(set(ids[upper:].tolist()))==base,
            "upper and base call counts")
    rescued = np.flatnonzero(events[:,8]>=0)
    prefix = int(rescued[0]) if len(rescued) else len(ids)
    expanded = events[events[:,3]>=0]
    attempts = x["semantic_attempts"]+x["chain_attempts"]
    require(x["semantic_prefix_reads"]==prefix and x["rescues"]==x["chain_reads"]==len(rescued)
            and x["chain_attempts"]==x["fifo_writes"]<=2*len(expanded)
            and x["fifo_skips"]+x["rescues"]==x["fifo_checks"]<=x["fifo_writes"]
            and x["fifo_peak"]<=x["fifo_writes"] and 1+x["semantic_reads"]+len(rescued)==base
            and w["visit_reads"]==1+x["semantic_attempts"]+x["fifo_checks"] and
            w["visit_writes"]==w["visit_resets"]==base and w["base_stops"]<=1 and
            (not w["base_stops"] or len(ids)==BUDGET),"FIFO, semantic or visit charge")
    require(x["base_expansions"]==len(expanded) and
            np.array_equal(np.sort(expanded[:,3]),np.arange(len(expanded))) and
            attempts==expanded[:,5].sum() and
            w["edge_reads"]==upper-w["level"]+w["upper_stops"]+attempts and
            x["base_expansions"]+w["level"]<=w["expansions"]<=len(ids) and
            x["prefix_expansions"]<=len(expanded) and upper<x["prefix_reads"]<=prefix,
            "edge attempts or pop counts")
    for name in ("checks","writes"):
        require(w["queue_"+name]==sum(x[k+"_"+name] for k in ("old","pending","result","fifo")),
                "queue charges")
    return prefix


def previous(trace,records,deferred):
    folder = deferred/"Cheap/original"
    earlier = columns(folder/"Deferred.npz")
    require(all(a.tobytes()==b.tobytes() for a,b in zip(trace,earlier,strict=True)),"F652 events")
    for row,old in zip(records,load(folder/"records.json"),strict=True):
        answer = dict(old["Deferred"]["answer"],ns=row["Deferred"]["answer"]["ns"])
        require(row["i"]==old["i"] and row["semantic"]==old["semantic"] and
                row["Deferred"]==dict(answer=answer,extra=old["Deferred"]["extra"]),"F652 decisions")


def traversal(arm,out,deferred,banks,cues,truth,exact,trace,build,replay):
    """Verify every actual call and rerank the *same* scored base only for old requests."""
    folder = out/arm
    records = load(folder/"records.json")
    require([r["i"] for r in records]==list(range(Q)),(arm,"request order"))
    if arm=="RR":
        previous(trace,records,deferred)
    source = banks[arm[1]]
    opposite = banks["Q" if arm[1]=="R" else "R"]
    def check(i):
        levels,ids,d,events = section(trace,i)
        row = records[i]
        w,x = row["Deferred"]["answer"],row["Deferred"]["extra"]
        boundary = charge(w,x,levels,ids,events)
        require(measure(source[ids],cues[i]).tobytes()==d.tobytes(),(arm,i,"kernel or key bank"))
        u = w["upper"]
        base,ds = ids[u:],d[u:]
        ranking,values,tie = ordered(base,ds)
        require(addresses(w["ranking"],N,4) and w["ranking"]==ranking and w["distances"]==values
                and row["semantic"]==ordered(ids[u:boundary],d[u:boundary])[0],(arm,i,"ranking"))
        error = float(max(abs(1.-dot(source[ranking],cues[i])-values)))
        other = None
        if i in truth:
            reranked,_,near = ordered(base,measure(opposite[base],cues[i]))
            other = reranked,near,bool(truth[i] in base)
        return ranking,tie,error,len(np.unique(ids)),other

    reads = ties = peak = rties = 0
    maxerr = 0.
    full,secondary,missed = [],[],dict(absent=[],ranked_out=[])
    totals = Counter()
    rescue = []
    fields = ("reads","upper","base","upper_stops","base_stops","expansions","edge_reads",
              "visit_reads","visit_writes","visit_resets","queue_checks","queue_writes")
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,(rank,tie,err,distinct,other) in enumerate(pool.map(check,range(Q))):
            full.append(rank)
            ties += tie
            maxerr = max(maxerr,err)
            w,x = records[i]["Deferred"]["answer"],records[i]["Deferred"]["extra"]
            if x["rescues"]:
                rescue.append(i)
            peak = max(x["fifo_peak"],peak)
            totals.update({k:w[k] for k in fields})
            totals.update({k:v for k,v in x.items() if k!="fifo_peak"})
            totals.update(queries=1,rescued=int(x["rescues"]>0),underfilled=int(w["reads"]<BUDGET),
                          distinct=distinct)
            if other is not None:
                rerank,near,present = other
                secondary.append(rerank)
                rties += near
                reads += w["base"]
                if i in exact and truth[i] not in rank:
                    missed["ranked_out" if present else "absent"].append(i)
    totals.update(max_fifo_peak=peak,max_error=maxerr,unpacked_bytes=sum(v.nbytes for v in trace),
                  packed_bytes=(folder/"Deferred.npz").stat().st_size)
    require(dict(totals)==replay["records"][arm]["result"]["Deferred"] and maxerr<=2.e-6,
            (arm,"trace totals or numerical error"))
    if arm=="RR":
        require(totals["reads"]==943340 and totals["rescues"]==0,"F652 endpoint")
    refresh = build["edges"] if arm[0]!=arm[1] else 0
    def describe(k):
        v = [r["Deferred"]["answer"][k] for r in records]
        p50,p95 = np.quantile(v,[.5,.95])
        return dict(total=sum(v),max=max(v),mean=sum(v)/len(v),p50=float(p50),p95=float(p95))
    cost = dict(totals,build=build["reads"],refresh=refresh,cutoff_ties=ties,rescue_ids=rescue,
                build_plus_queries=build["reads"]+totals["reads"],edges=describe("edge_reads"),
                lookup=dict(describe("reads"),ns=describe("ns")),
                total=build["reads"]+totals["reads"]+refresh)
    hits = {i for i,ids in zip(truth,secondary,strict=True) if truth[i] in ids}
    require(hits.isdisjoint(missed["absent"]),(arm,"reopening during diagnostic"))
    rerank = dict(total=len(hits),reads=reads,ranking=secondary,cutoff_ties=rties,
                  retained=sorted(hits&exact),gained=sorted(hits-exact),lost=sorted(exact-hits))
    return full,missed,cost,rerank


def routes(left,right):
    """Compare the observable (level, address) sequences independently of distance changes."""
    changes = []
    counts = Counter()
    for i in range(Q):
        la,a,_,_ = section(left,i)
        lb,b,_,_ = section(right,i)
        ua,ub = int(np.count_nonzero(la)),int(np.count_nonzero(lb))
        n = min(len(a),len(b))
        diff = np.flatnonzero((a[:n]!=b[:n])|(la[:n]!=lb[:n]))
        first = int(diff[0]) if len(diff) else n if len(a)!=len(b) else None
        changes.append(first)
        common = len(np.intersect1d(a[ua:],b[ub:],assume_unique=True))
        counts.update(same_entry=int(a[ua]==b[ub]),same_calls=int(first is None),
                      same_upper=int(ua==ub and (first is None or first>=ua)),
                      intersection=common,union=len(a)-ua+len(b)-ub-common)
    return dict(counts,first_difference=changes)


def evaluate(panel,cases,ranks):
    """Join by original request ID, requiring every support in the four returns."""
    report = {}
    for label,idx in cases.items():
        supports = {i:set(panel[i]["support"]) for i in idx}
        group = report[label] = dict(queries=len(idx))
        wins = {}
        for a in METHODS:
            offered = {i:set(ranks[a][i]) for i in idx}
            success = wins[a] = {i for i in idx if supports[i]<=offered[i]}
            eligible = wins["Flat"]
            overlap = [len(offered[i].intersection(ranks["Flat"][i])) for i in idx]
            group[a] = dict(all=len(success),any=sum(bool(offered[i]&supports[i]) for i in idx),
                            kept=len(success&eligible),gained=len(success-eligible),
                            lost=len(eligible-success),distinct=len(set().union(*(supports[i] for i in success))),
                            overlap=sum(overlap),same_set=overlap.count(4),
                            same_first=sum(ranks[a][i][0]==ranks["Flat"][i][0] for i in idx),
                            same_order=sum(ranks[a][i]==ranks["Flat"][i] for i in idx))
        require(len(eligible)==EXACT[label] and (label not in BASELINE or
                len(wins["RR"])==BASELINE[label]),(label,"changed flat or raw endpoint"))
        if label=="old":
            old = wins
    require(report["old"]["RR"]["kept"]==558,"F652 exact retention")
    return report,old


def paired(panel,old,success):
    """Apply the same article multiplicities to *sets* of retained requests."""
    articles = sorted({panel[i]["article"] for i in old})
    require(len(articles)==43 and len(old)==638 and len(success["Flat"])==580,"paired sources")
    weights = np.random.default_rng(658).multinomial(43,[1/43]*43,size=20000)
    eligible = success["Flat"]
    kept = {a:hits&eligible for a,hits in success.items()}
    draws = {}
    for a,ids in kept.items():
        count = Counter(panel[i]["article"] for i in ids)
        draws[a] = weights@np.asarray([count[k] for k in articles])
    require(draws["Flat"].min()>0,"empty article replicate")

    def interval(*terms):
        net = sum(sign*len(kept[a]) for sign,a in terms)
        gain = sum(sign*draws[a] for sign,a in terms)
        interval = np.percentile(gain/draws["Flat"],[2.5,97.5])
        return dict(articles=43,point=net/580,ci95=interval.tolist())
    rates = {a:interval((1,a)) for a in METHODS}
    ids = {a:dict(retained=sorted(kept[a]),gained=sorted(h-eligible),lost=sorted(eligible-h))
           for a,h in success.items()}
    changes,effects = {},{}
    for name in CONTRASTS:
        a,b = name.split("-")
        effects[name] = interval((1,a),(-1,b))
        changes[name] = dict(gained=sorted(kept[a]-kept[b]),lost=sorted(kept[b]-kept[a]),
                             common=sorted(kept[a]&kept[b]))
    effects["interaction"] = interval((1,"QQ"),(-1,"QR"),(-1,"RQ"),(1,"RR"))
    return rates,dict(ids=ids,changes=changes,effects=effects)


def sizes(prior,build):
    raw,expanded = (build[k]["bytes"] for k in "RQ")
    compact = expanded-N*(3072-388)
    return dict(raw_bytes=raw,packed_bytes=compact,ratio=compact/raw,bytes_saved=raw-compact,
                raw_vector_bytes=N*3072,packed_vector_bytes=N*388,raw_metadata_bytes=raw-N*3072,
                packed_metadata_bytes=compact-N*388,expanded_bytes=expanded,
                source_jsonl_bytes=(prior/"windows.jsonl").stat().st_size,cue_bytes=Q*3072,
                native_bytes={k:5264+3849*N for k in NAMES.values()})


def review(prior,cap,deferred,out,spec):
    from .quant_gate import verify
    proof = verify(prior,cap,deferred,out,spec)
    summary,live,replay,packed,codec,flat = (load(out/(k+".json")) for k in
                          ("summary","live","replay","packed","codec","exact"))
    files = files_and_pins(prior,out,proof,summary,live,replay,packed)
    require(summary["build"]==live["build"] and summary["codec"]==codec and
            summary["packed"]==packed and proof["raw"]==RAW,"evidence changed")
    raw = proof["initial"]["Raw"]
    require(raw["flat"]>=.8*192 and raw["flat_displaced"]<=.05*192 and
            (raw["graph"],raw["graph_displaced"])==(186,2),"initial reference")
    x,cues,reference = inputs(prior)
    panel = load(prior/"panel.json")
    cases = groups(panel)
    truth = {i:panel[i]["support"][0] for i in cases["old"]}
    quant,payload = keys(out,x,codec)
    banks = {"R":x,"Q":quant}
    build = construction(cap,out,banks,payload,live,replay,packed)
    storage = sizes(prior,build)
    print("Verified two insert ledgers and compact image",storage["packed_bytes"],flush=True)
    ranks,diagnostic = exhaustive(reference,flat,quant,cues)
    print("Verified QFlat exhaustive ranks",diagnostic,flush=True)
    exact = {i for i,target in truth.items() if target in ranks["Flat"][i]}
    cost = {a:dict(queries=Q,reads=N*Q,total=N*Q,build=0,refresh=0,seconds=v["seconds"])
            for a,v in flat.items()}
    paths,losses,rerank = {},{},{}
    for key in "RQ":
        a,b = key+"Q",key+"R"
        calls = {k:columns(out/k/"Deferred.npz") for k in (a,b)}
        paths[a+"-"+b] = routes(calls[a],calls[b])
        for arm,trace in calls.items():
            ranks[arm],losses[arm],cost[arm],rerank[arm] = traversal(
                    arm,out,deferred,banks,cues,truth,exact,trace,build[key],replay)
            timer = live["records"][arm]
            for k in ("setup_seconds","refresh_seconds","temporary_bytes"):
                cost[arm][k] = timer["result"][k]
            cost[arm].update(seconds=timer["seconds"],peak_rss=timer["peak_rss"])
            elapsed = summary["rerank"][arm]["seconds"]
            require(elapsed>0,"offline rerank duration")
            rerank[arm].update(seconds=elapsed)
            print(arm,"verified",cost[arm]["reads"],"scores and",len(losses[arm]["absent"]),
                  "unreached targets",flush=True)
        del calls,trace
    counts,old = evaluate(panel,cases,ranks)
    ratios,paired_results = paired(panel,cases["old"],old)
    for arm in METHODS:
        counts["old"][arm]["retention"] = ratios[arm]
    require(cost["RR"]["total"]==88037349 and cost["Flat"]["reads"]==122421248,"baseline bills")
    work = dict(archived_build=build["R"]["reads"],fresh_build=build["Q"]["reads"],
                lookups=sum(cost[a]["reads"] for a in GRAPHS),scans=2*N*Q,
                refresh=build["R"]["edges"]+build["Q"]["edges"],
                offline_rerank=sum(r["reads"] for r in rerank.values()),
                trace_bytes=sum(cost[a]["unpacked_bytes"] for a in GRAPHS),
                trace_file_bytes=sum(cost[a]["packed_bytes"] for a in GRAPHS))
    decision = dict(quality=len(exact&old["QQ"])>=522,
                    cheaper=build["Q"]["reads"]+cost["QQ"]["reads"]<N*Q,
                    smaller=4*storage["packed_bytes"]<=storage["raw_bytes"])
    checked = dict(**counts,**paired_results,work=work,cost=cost,losses=losses,rerank=rerank,
                   routes=paths,storage=storage,seed=658,draws=20000,
                   decision=decision,passed=all(decision.values()))
    for k,v in checked.items():
        require(summary[k]==v,("F658 score mismatch",k))
    require(all(digest(out/f)==h for f,h in files.items()),"outputs changed during replay")
    return dict(files=files,queries=4*Q,**checked,
                diagnostic=dict(QFlat=diagnostic,trace_scores=work["lookups"],
                                opposite_scores=work["offline_rerank"],wide_winners=4*4*Q,
                                reconstruction_scores=N))


def run(prior,cap,deferred,out,spec):
    result = review(prior,cap,deferred,out,spec)
    save(out/"audit.json",result)
    print("F658 independent replay",result["decision"],"passed",result["passed"],flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
