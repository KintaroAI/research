"""F658. Score frozen graph choices against the original raw exact reference.

The first letter selects the construction bank, the second the lookup bank.
All IDs are original arrival indices. Alternate rescoring is diagnostic only.
"""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .audit import load, require, save
from .cap_index import budget
from .graph_audit import distances
from .graph_gate import GROUPS, available, examples, reference
from .graph_score import distribution, evaluate, paired, timed
from .growth_walk import N, read
from .model import digest
from .pending_run import manifest
from .pending_score import changes
from .quant_walk import ARMS, BANK, SNAP, endpoint, inputs


SEED, DRAWS = 658, 20000
Q = available(N)
FLAT = ("Flat","QFlat")
COMPARISONS = ("QQ-RR","RQ-RR","QR-RR","QQ-QR","QQ-RQ","QFlat-Flat")
DOCS = ("qualification.json","live.json","replay.json","exact.json","codec.json","packed.json")


def identities(keys,hit,flat):
    def select(mask):
        return [keys[i] for i in np.flatnonzero(mask)]
    return dict(retained=select(flat&hit),gained=select(~flat&hit),lost=select(flat&~hit))


def outcomes(panel,keys,ranks):
    groups = {g:[i for i,t in enumerate(panel) if t["group"]==g] for g in GROUPS}
    groups["first"] = list(examples(panel).values())
    require(groups["old"]==keys and len(keys)==638 and len(groups["first"])==192,"groups")
    report = {}
    for name,ids in groups.items():
        batch = {a:[bank[i] for i in ids] for a,bank in ranks.items()}
        report[name],flags = evaluate(panel,ids,batch)
        if name=="old":
            old = flags
    expected = dict(old=580,first=171,newer=146,two=13,three=1,four=0)
    require(all(report[g]["Flat"]["all"]==v for g,v in expected.items()),"raw denominators")
    require(all(report[g]["RR"]["all"]==v for g,v in
                dict(old=559,newer=138,two=12,three=1,four=0).items()) and
            report["old"]["RR"]["kept"]==558,"F652 endpoint retention")
    flat = old["Flat"]
    interval = paired(panel,keys,seed=SEED,draws=DRAWS)
    report["ids"] = {a:identities(keys,v,flat) for a,v in old.items()}
    for a,mask in old.items():
        report["old"][a]["retention"] = interval(mask,flat)
    report["effects"],report["changes"] = {},{}
    for key in COMPARISONS:
        a,b = key.split("-")
        report["effects"][key] = interval(old[a].astype(int)-old[b],flat)
        report["changes"][key] = changes(old[a],old[b],flat,keys)
    interaction = old["QQ"].astype(int)-old["QR"]-old["RQ"]+old["RR"]
    report["effects"]["interaction"] = interval(interaction,flat)
    return report,flat


def calls(trace,i):
    lo,hi = trace["offsets"][i:i+2]
    levels = trace["levels"][lo:hi]
    ids = trace["ids"][lo:hi]
    upper = int(np.count_nonzero(levels))
    require((levels[:upper]>0).all() and (levels[upper:]==0).all() and len(ids)-upper>=4,
            (i,"descent and base candidates"))
    return levels,ids,trace["distances"][lo:hi],upper


def routes(left,right,count):
    """Compare calls as (level, arrival ID) in order, excluding the score itself."""
    first = []
    same_entry = same_upper = overlap = union = 0
    for i in range(count):
        l,x,_,a = calls(left,i)
        r,y,_,b = calls(right,i)
        stop = min(len(x),len(y))
        diff = np.flatnonzero((l[:stop]!=r[:stop])|(x[:stop]!=y[:stop]))
        k = int(diff[0]) if len(diff) else stop
        first.append(None if k==len(x)==len(y) else k)
        same_entry += int(x[a]==y[b])
        same_upper += int(a==b and k>=a)
        p,q = set(x[a:].tolist()),set(y[b:].tolist())
        overlap += len(p&q)
        union += len(p|q)
    return dict(same_entry=same_entry,same_upper=same_upper,same_calls=first.count(None),
                first_difference=first,intersection=overlap,union=union)


def rank(ids,scores):
    order = np.lexsort((ids,scores))
    tie = len(order)>4 and bool(scores[order[3]]==scores[order[4]])
    return ids[order[:4]].tolist(),tie


def diagnose(arm,rows,trace,keys,panel,lost,other,cues,flat):
    """Separate missing candidates from ranking misses, then change only final ranking."""
    start = perf_counter()
    absent,ranked_out,reranked = [],[],[]
    misses = set(lost)
    reads = ties = new_ties = 0
    wanted = set(keys)
    for i,r in enumerate(rows):
        _,ids,dist,u = calls(trace,i)
        w = r["Deferred"]["answer"]
        ids,dist = ids[u:],dist[u:]
        current,tie = rank(ids,dist)
        require(r["i"]==i and u==w["upper"] and len(ids)==w["base"] and
                current==w["ranking"],(i,arm,"scored base ranking"))
        ties += int(tie)
        if i not in wanted:
            continue
        require(keys[len(reranked)]==i,(arm,i,"old request order"))
        target, = panel[i]["support"]
        if i in misses:
            (ranked_out if target in ids else absent).append(i)
        # Match the native scoring precision, with the other bank and no new candidates.
        alternate,tie = rank(ids,distances(other[ids],cues[i]))
        reranked.append(alternate)
        new_ties += int(tie)
        reads += len(ids)
    hit = np.array([panel[i]["support"][0] in r for i,r in zip(keys,reranked,strict=True)])
    result = identities(keys,hit,flat)
    require(sorted(absent+ranked_out)==lost and set(absent)<=set(result["lost"]),
            (arm,"lost identity partition"))
    result.update(reads=reads,total=int(hit.sum()),ranking=reranked,cutoff_ties=new_ties,
                  seconds=perf_counter()-start)
    return dict(absent=absent,ranked_out=ranked_out),result,ties


def charge(arm,rows,live,replay,ties):
    timer = live["records"][arm]
    info = timer["result"]
    bill = replay["records"][arm]["result"]["Deferred"]
    source,lookup = (live["build"][BANK[k]] for k in arm)
    require(info["source_sha256"]==source["sha256"] and
            info["topology_digest"]==source["topology_digest"] and
            info["build_keys_sha256"]==source["keys_sha256"] and
            info["score_keys_sha256"]==lookup["keys_sha256"] and
            info["refresh_scores"]==(0 if arm[0]==arm[1] else source["stats"]["edges"]),
            (arm,"banks or graph"))
    work = [r["Deferred"]["answer"] for r in rows]
    extra = [r["Deferred"]["extra"] for r in rows]
    require(bill["queries"]==len(rows)==Q and all(
            4<=w["reads"]==w["upper"]+w["base"]<=w["budget"]==w["bound"]==budget(N) and
            w["ns"]>0 and w["cache_reads"]==0 for w in work),(arm,"budget"))
    for k in ("reads","upper","base","upper_stops","base_stops","expansions","edge_reads",
              "visit_reads","visit_writes","visit_resets","queue_checks","queue_writes"):
        require(bill[k]==sum(w[k] for w in work),(arm,k,"query counters"))
    for k in extra[0].keys()-{"fifo_peak"}:
        require(bill[k]==sum(x[k] for x in extra),(arm,k,"queue counters"))
    rescue = [i for i,x in enumerate(extra) if x["rescues"]]
    require(len(rescue)==bill["rescued"] and bill["max_fifo_peak"]==max(x["fifo_peak"] for x in extra)
            and bill["underfilled"]==sum(w["reads"]<budget(N) for w in work),(arm,"coverage"))
    subtotal = source["reads"]+bill["reads"]
    return dict(**bill,build=source["reads"],refresh=info["refresh_scores"],build_plus_queries=subtotal,
                total=subtotal+info["refresh_scores"],cutoff_ties=ties,rescue_ids=rescue,
                lookup=timed([w["reads"] for w in work],[w["ns"] for w in work]),
                edges=distribution([w["edge_reads"] for w in work]),setup_seconds=info["setup_seconds"],
                refresh_seconds=info["refresh_seconds"],temporary_bytes=info["temporary_bytes"],
                seconds=timer["seconds"],peak_rss=timer["peak_rss"])


def storage(prior,live,packed,codec):
    raw,quant = (live["build"][a] for a in ("Raw","Quant"))
    small = packed["packed_bytes"]
    require(packed["n"]==N and packed["edges"]==quant["stats"]["edges"] and
            packed["restored_sha256"]==quant["sha256"] and
            packed["topology_digest"]==quant["topology_digest"] and
            packed["expanded_bytes"]==quant["bytes"] and
            packed["expanded_vector_bytes"]==codec["raw_bytes"]==N*3072 and
            packed["payload_bytes"]==codec["bytes"]==N*388 and
            small==quant["bytes"]-N*2684 and raw["bytes"]==423575600 and
            packed["graph_allocated_bytes"]==quant["stats"]["allocated_bytes"],
            "compact image round trip or storage")
    return dict(raw_bytes=raw["bytes"],packed_bytes=small,ratio=small/raw["bytes"],
                bytes_saved=raw["bytes"]-small,raw_vector_bytes=N*3072,
                packed_vector_bytes=N*388,raw_metadata_bytes=raw["bytes"]-N*3072,
                packed_metadata_bytes=small-N*388,expanded_bytes=quant["bytes"],
                source_jsonl_bytes=(prior/"windows.jsonl").stat().st_size,cue_bytes=Q*3072,
                native_bytes={k:v["stats"]["allocated_bytes"] for k,v in live["build"].items()})


def score(prior,cap,deferred,out,live,replay,packed):
    banks,cues = inputs(prior,out)
    panel = load(prior/"panel.json")
    keys = [i for i,t in enumerate(panel) if t["group"]=="old"]
    require(len(panel)==Q and endpoint(out/"RR",deferred/"Cheap/original")==943340 and
            live["build"]["Raw"]["sha256"]==digest(cap/SNAP),"original controls")
    exact = load(out/"exact.json")
    ranks = {a:exact[a]["ranking"] for a in FLAT}
    refs = reference(prior)
    require(ranks["Flat"]==[refs[N,i]["Flat"]["ranking"] for i in range(Q)] and
            all(exact[a]["reads"]==N*Q for a in FLAT),"exhaustive controls")
    records = {a:load(out/a/"records.json") for a in ARMS}
    ranks.update({a:[r["Deferred"]["answer"]["ranking"] for r in rows] for a,rows in records.items()})
    require(all(len(batch)==Q and all(len(v)==len(set(v))==4 and all(type(i) is int and
                0<=i<N for i in v) for v in batch) for batch in ranks.values()),"top four domain")
    result,flat = outcomes(panel,keys,ranks)
    codec = load(out/"codec.json")
    sizes = storage(prior,live,packed,codec)
    cost = {a:dict(queries=Q,reads=N*Q,build=0,refresh=0,total=N*Q,
                   seconds=exact[a]["seconds"]) for a in FLAT}
    losses,rerank,paths = {},{},{}
    for raw,quant in (("RR","RQ"),("QR","QQ")):
        traces = {a:read(out/a,"Deferred") for a in (raw,quant)}
        paths[quant+"-"+raw] = routes(traces[quant],traces[raw],Q)
        for arm in (raw,quant):
            other = banks["R" if arm[1]=="Q" else "Q"]
            losses[arm],rerank[arm],ties = diagnose(
                arm,records[arm],traces[arm],keys,panel,result["ids"][arm]["lost"],other,cues,flat)
            cost[arm] = charge(arm,records[arm],live,replay,ties)
        del traces
    require(cost["RR"]["total"]==88037349 and cost["RR"]["rescues"]==0,"published RR bill")
    decision = dict(quality=result["old"]["QQ"]["kept"]>=522,
                    cheaper=cost["QQ"]["total"]<cost["Flat"]["total"],
                    smaller=4*sizes["packed_bytes"]<=sizes["raw_bytes"])
    work = dict(archived_build=live["build"]["Raw"]["reads"],fresh_build=live["build"]["Quant"]["reads"],
                lookups=sum(cost[a]["reads"] for a in ARMS),refresh=sum(cost[a]["refresh"] for a in ARMS),
                scans=sum(cost[a]["reads"] for a in FLAT),offline_rerank=sum(r["reads"] for r in rerank.values()),
                trace_bytes=sum(cost[a]["unpacked_bytes"] for a in ARMS),
                trace_file_bytes=sum(cost[a]["packed_bytes"] for a in ARMS))
    result.update(storage=sizes,cost=cost,build=live["build"],codec=codec,packed=packed,work=work,
                  losses=losses,rerank=rerank,routes=paths,decision=decision,passed=all(decision.values()),
                  seed=SEED,draws=DRAWS)
    return result


def run(prior,cap,deferred,out,spec):
    from .quant_gate import verify
    verify(prior,cap,deferred,out,spec)
    require(not (out/"summary.json").exists(),"fresh scores")
    live,replay,packed = (manifest(out,f) for f in ("live","replay","packed"))
    require(replay["files"]=={**live["files"],"live.json":digest(out/"live.json")} and
            packed["compact_sha256"]==digest(out/"Quant/compact.bin"),"changed traces or packed graph")
    files = {f:digest(out/f) for f in DOCS}
    report = score(prior,cap,deferred,out,live,replay,packed)
    require(all(digest(out/k)==v for k,v in files.items()),"score inputs changed")
    save(out/"summary.json",dict(files=files,**report))
    print("F658 retained",{a:report["old"][a]["kept"] for a in (*FLAT,*ARMS)},report["decision"])


if __name__=="__main__":
    if len(sys.argv)!=6:
        sys.exit("usage: python -m e5_memory.quant_score PRIOR CAP DEFERRED OUT SPEC")
    run(*map(Path,sys.argv[1:]))
