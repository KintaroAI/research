"""F655 independent score audit of the original-order prefix walks.

Read the raw traces in score order, including the entry descent in every
cutoff. Replay already certifies graph edges, queue operations and dot products.
No production search or scoring imports.
"""
from pathlib import Path
import sys

import numpy as np

from .audit import require, save
from .cap_cost import check_cost
from .graph_audit import PINNED, digest, load, read_log
from .growth_audit import SCALES, addresses
from .place_audit import EXACT, N, Q, checked_files, groups


SIZES = {"Cheap":SCALES, "Path":(N,)}
WALKS = ("Pending","Deferred")
ARMS = ("Flat","Bound",*WALKS,"Semantic","MatchPending","MatchDeferred")
FILES = ("records.json","Pending.npz","Deferred.npz")
F639 = dict(zip(SCALES,zip((632,631,628,624,616,606,596,580),
                           (627,626,619,618,609,584,572,545)),strict=True))
F652 = {"Cheap":(558,558), "Path":(558,562)}
SEED, DRAWS = 655, 20000


def requests(sizes):
    # F624 schedules the entire 168-question newer panel only at the endpoint.
    return {(n,i) for n in sizes for i in range(Q if n==N else 766)}


def columns(folder,arm,n,count,limit,ref):
    with np.load(folder/(arm+".npz"),allow_pickle=False) as z:
        data = dict(z)
    keys = ("offsets","levels","ids","distances","events")
    off,levels,ids,dist,events = (data[k] for k in keys)
    require(data.keys()==set(keys) and off.dtype==np.int64 and off.shape==(count+1,) and
            off[0]==0 and (np.diff(off)>0).all() and np.diff(off).max()<=limit and
            levels.shape==ids.shape==dist.shape==(off[-1],) and levels.dtype==np.int8 and
            ids.dtype==np.int32 and ids.min()>=0 and ids.max()<n and
            dist.dtype==np.float32 and np.isfinite(dist).all() and events.dtype==np.int32 and
            events.shape==(len(ids),9) and events[:,8].min()>=-1,(folder,arm,"trace columns"))
    if n==N:
        with np.load(ref/(arm+".npz"),allow_pickle=False) as saved:
            require(set(saved.files)==set(keys),(ref,arm,"F652 schema"))
            for k,x in data.items():
                y = saved[k]
                require(x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),
                        (folder,arm,k,"F652 trace changed"))
    return off,levels,ids,dist,events


def top(trace,n,i,arm,cut,row,bound,limit):
    off,*cols = trace
    lo,hi = off[i:i+2]
    levels,ids,dist,events = (v[lo:hi] for v in cols)
    work,extra = row[arm]["answer"],row[arm]["extra"]
    start = work["upper"]
    require(bound["upper"]==start and work["budget"]==work["bound"]==limit and
            0<=start<cut<=len(ids)==work["reads"]<=limit and work["ns"]>0 and
            (levels[:start]>0).all() and (levels[start:]==0).all() and
            len(ids)-start==len(set(ids[start:].tolist()))==work["base"] and
            work["base"]>=4, (n,i,arm,"descent, budget or repeats"))
    entry = ids[:start+1],dist[:start+1].view(np.uint32),levels[:start+1]
    # Smaller distance wins, with arrival ID as the tie break. Restrict the
    # same ordering to the earlier guaranteed prefix for each counterfactual.
    order = start+np.lexsort((ids[start:],dist[start:]))
    full = ids[order[:4]].tolist()
    matched = ids[order[order<cut][:4]].tolist()
    require(full==work["ranking"] and addresses(work["ranking"],n,4) and
            work["distances"]==dist[order[:4]].tolist() and matched==row["matched"][arm]
            and addresses(row["matched"][arm],n,len(matched)),(n,i,arm,"top four"))
    rescue = np.flatnonzero(events[:,8]>=0)
    end = int(rescue[0]) if len(rescue) else len(ids)
    require(start<end==extra["semantic_prefix_reads"] and
            len(rescue)==extra["rescues"]==(extra["chain_reads"] if arm=="Deferred" else 0),
            (n,i,arm,"first rescue"))
    semantic = ids[order[order<end][:4]].tolist()
    return full,matched,entry,semantic,end


def rankings(folder,ref,n,flat,bound,rows,limit):
    count = Q if n==N else 766
    require(len(rows)==len(flat)==len(bound)==count,(folder,"query count"))
    traces = {a:columns(folder,a,n,count,limit,ref) for a in WALKS}
    old = load(ref/"records.json") if n==N else None
    if n==N:
        require(len(old)==count,(ref,"F652 coverage"))
    ranks = {a:[] for a in ARMS}
    fallback = []
    for i,row in enumerate(rows):
        require(row["i"]==i and flat[i]["reads"]==n and
                4<=bound[i]["reads"]<=bound[i]["bound"]==bound[i]["budget"]==limit,
                (folder,i,"control budget or alignment"))
        for a,r in (("Flat",flat[i]),("Bound",bound[i])):
            require(addresses(r["ranking"],n,4),(folder,i,a,"control addresses"))
            ranks[a].append(r["ranking"])
        cut = min(int(t[0][i+1]-t[0][i]) for t in traces.values())
        require(row["matched"]["reads"]==cut,(folder,i,"matched work"))
        for a,t in traces.items():
            full,short,entry,semantic,end = top(t,n,i,a,cut,row,bound[i],limit)
            ranks[a].append(full)
            ranks["Match"+a].append(short)
            if a=="Pending":
                shared = entry
                require(row[a]["extra"]["prefix_reads"]==bound[i]["reads"],
                        (folder,i,"historical beam cost"))
            else:
                require(all(np.array_equal(x,y) for x,y in zip(shared,entry,strict=True)) and
                        semantic==row["semantic"] and addresses(row["semantic"],n,len(semantic)),
                        (folder,i,"descent or semantic ranking"))
                ranks["Semantic"].append(semantic)
                if end<row[a]["answer"]["reads"]:
                    fallback.append(i)
            if n==N:
                past,now = old[i][a],row[a]
                require(old[i]["i"]==i and old[i]["semantic"]==row["semantic"] and
                        past["extra"]==now["extra"] and
                        dict(past["answer"],ns=now["answer"]["ns"])==now["answer"],
                        (folder,i,a,"F652 answer or work"))
    return ranks,fallback


def outcomes(panel,indices,ranks):
    truth = {i:set(panel[i]["support"]) for i in indices}
    flat = ranks["Flat"]
    wins = {a:{i for i in indices if truth[i].issubset(r[i])} for a,r in ranks.items()}
    exact = wins["Flat"]
    result = dict(queries=len(indices))
    for a,r in ranks.items():
        hits = wins[a]
        result[a] = dict(all=len(hits),kept=len(hits&exact),lost=len(exact-hits),
                         gained=len(hits-exact),distinct=len({p for i in hits for p in truth[i]}),
                         any=sum(bool(truth[i].intersection(r[i])) for i in indices),
                         overlap=sum(len(set(flat[i]).intersection(r[i])) for i in indices),
                         same_set=sum(set(flat[i])==set(r[i]) for i in indices),
                         same_order=sum(flat[i]==r[i] for i in indices),
                         same_first=sum(flat[i][0]==r[i][0] for i in indices))
    return result,wins


def intervals(panel,old):
    article = sorted({panel[i]["article"] for i in old})
    require(len(article)==43 and len(old)==638,"old article coverage")
    cluster = {i:article.index(panel[i]["article"]) for i in old}
    weights = np.random.default_rng(SEED).multinomial(43,[1/43]*43,DRAWS)

    def tally(ids):
        return np.bincount([cluster[i] for i in ids],minlength=43)

    def apply(wins,report):
        exact = wins["Flat"]
        denominator = weights@tally(exact)
        require(denominator.min()>0,"empty article draw")
        base = tally(wins["Pending"]&exact)
        for a,hits in wins.items():
            kept = tally(hits&exact)
            for k,x in (("retention",kept),("vs_pending",kept-base)):
                ci = np.percentile((weights@x)/denominator,[2.5,97.5])
                report[a][k] = dict(point=int(x.sum())/len(exact),ci95=ci.tolist(),articles=43)
    return apply


def identities(wins,history):
    """Ignore losses caused solely by the moving exact denominator."""
    ids = {}
    exact = wins["Flat"]
    for a,hits in wins.items():
        kept = hits&exact
        history[a].append(kept)
        past = history[a][:-1]
        previous = past[-1] if past else set()
        ids[a] = dict(retained=sorted(kept),gained=sorted(hits-exact),lost=sorted(exact-hits),
                      survived=sorted(set.intersection(*history[a])),
                      returned=sorted((kept-previous)&set().union(*past)),
                      dropped=sorted(previous&(exact-hits)))
    return ids


def changes(wins,after,before):
    a,b = (wins[k]&wins["Flat"] for k in (after,before))
    return dict(gained=sorted(a-b),lost=sorted(b-a),common=sorted(a&b))


def counters(rows,arm,limit):
    work = [r[arm]["answer"] for r in rows]
    extra = [r[arm]["extra"] for r in rows]
    result = dict(queries=len(work),underfilled=sum(r["reads"]<limit for r in work),
                  rescued=sum(x["rescues"]>0 for x in extra),
                  max_fifo_peak=max(x["fifo_peak"] for x in extra))
    for k in ("reads","upper","base","upper_stops","base_stops","expansions","edge_reads",
              "visit_reads","visit_writes","visit_resets","queue_checks","queue_writes"):
        result[k] = sum(r[k] for r in work)
    for k in extra[0].keys()-{"fifo_peak"}:
        result[k] = sum(x[k] for x in extra)
    return result


def distribution(values):
    v = np.asarray(values)
    median,p95 = np.quantile(v,[.5,.95])
    return dict(total=int(v.sum()),mean=float(v.mean()),p50=float(median),p95=float(p95),max=int(v.max()))


def costs(n,last,limit,flat,bound,rows,inserts,paid,live,replay):
    require(live["queries"]==len(rows) and live["bound_reads"]==sum(r["reads"] for r in bound)
            and live["stats"]["n"]==live["audit"]["reachable"]==n,(n,"live coverage"))
    result = dict(cap=limit,graph=live["stats"],
                  semantic=distribution([r["Deferred"]["extra"]["semantic_prefix_reads"] for r in rows]),
                  matched=distribution([r["matched"]["reads"] for r in rows]))
    for k,part in (("writes",inserts[:n]),("increment",inserts[last:n])):
        result[k] = dict(distribution(part[:,0]),ns=distribution(part[:,1]))
    for a in paid:
        work = flat if a=="Flat" else bound if a=="Bound" else [r[a]["answer"] for r in rows]
        charge = distribution([r["reads"] for r in work])
        charge["ns"] = distribution([round(r["ms"]*1e6) if a=="Flat" else r["ns"] for r in work])
        paid[a] += charge["total"]
        build = 0 if a=="Flat" else result["writes"]["total"]
        charge.update(build=build,cumulative_queries=paid[a],cumulative_total=build+paid[a])
        if a!="Flat":
            charge["entries"] = distribution([r["base"] for r in work])
            charge["edges"] = distribution([r["edge_reads"] for r in work])
        if a in WALKS:
            actual = counters(rows,a,limit)
            require(actual["reads"]==charge["total"] and replay[a]["max_error"]<=2.e-6 and
                    all(replay[a][k]==v for k,v in actual.items()),(n,a,"replay counters"))
            charge.update(replay[a])
        result[a] = charge
    return result


def review(g,src,deferred,out,panel,keys,refs,gate,live,replay,saved,interval):
    sizes = SIZES[g]
    controls = read_log(src/"results.jsonl",requests(sizes))
    inserts = np.load(src/"inserts.npy",allow_pickle=False)
    historical = check_cost(inserts,list(controls.values()),N)
    require(historical["reads"]=={"Cheap":90831721,"Path":89229534}[g],(g,"archived bill"))
    history = {a:[] for a in ARMS}
    paid = dict.fromkeys(("Flat","Bound",*WALKS),0)
    scales,last = {},0
    require(saved["scales"].keys()==set(map(str,sizes)),(g,"prefix schedule"))
    for n in sizes:
        name = f"{g}/{n}"
        limit = 352+94*(n.bit_length()-11)
        require(live[name]["snapshot"]==replay[name]["snapshot"]==gate["snapshots"][g][str(n)],
                (name,"wrong graph"))
        available = {k:q for k,q in keys.items() if n==N or k!="newer"}
        count = Q if n==N else 766
        require(set().union(*available.values())==set(range(count)) and
                all(max(panel[i]["support"])<n for i in range(count)),(name,"visibility"))
        flat = [refs[n,i] for i in range(count)]
        bound = [controls[n,i]["Bound"] for i in range(count)]
        rows = load(out/name/"records.json")
        ranks,fallback = rankings(out/name,deferred/g/"original",n,flat,bound,rows,limit)
        scale = scales[str(n)] = dict(fallback=fallback)
        for label,indices in available.items():
            scale[label],wins = outcomes(panel,indices,ranks)
            if n==N:
                require(len(wins["Flat"])==EXACT[label],(name,label,"eligibility"))
            if label=="old":
                interval(wins,scale[label])
                scale["ids"] = identities(wins,history)
                scale["changes"] = changes(wins,"Deferred","Pending")
                scale["matched_changes"] = changes(wins,"MatchDeferred","MatchPending")
                scale["fallback_changes"] = changes(wins,"Deferred","Semantic")
        old = scale["old"]
        reference = F639[n] if g=="Cheap" else (580,549)
        require((old["Flat"]["all"],old["Bound"]["kept"])==reference,(name,"prior hits"))
        cost = scale["cost"] = costs(n,last,limit,flat,bound,rows,inserts,paid,
                                      live[name]["result"],replay[name]["result"])
        require(cost["Deferred"]["rescued"]==len(fallback),(name,"rescue count"))
        scale["quality"] = 10*old["Deferred"]["kept"]>=9*old["Flat"]["all"]
        scale["cheaper"] = cost["Deferred"]["cumulative_total"]<cost["Flat"]["cumulative_total"]
        scale["passed"] = scale["quality"] and scale["cheaper"]
        expected = saved["scales"][str(n)]
        require(scale.keys()==expected.keys(),(name,"groups and diagnostics"))
        for k,v in scale.items():
            require(v==expected[k],(name,k,"audit mismatch"))
        last = n
    end = scales[str(N)]
    endpoint = {a:end["cost"][a]["total"] for a in WALKS}
    require(tuple(end["old"][a]["kept"] for a in WALKS)==F652[g] and
            endpoint==live[f"{g}/{N}"]["result"]["endpoint"]==saved["endpoint"] and
            end["cost"]["Bound"]["cumulative_total"]==historical["reads"],(g,"endpoint"))
    common = {a:sorted(set.intersection(*seq)) for a,seq in history.items()}
    passed = all(r["passed"] for r in scales.values())
    require(common==saved["common"] and saved["passed"] is passed,(g,"shared hits or decision"))
    print(g,"prefixes",len(sizes),"kept",[s["old"]["Deferred"]["kept"] for s in scales.values()],
          "passed",passed,flush=True)
    return dict(scales=scales,common=common,endpoint=endpoint,passed=passed)


def run(prior,cap,edge,deferred,out,spec):
    from .walk_gate import verify
    gate = verify(prior,cap,edge,deferred,out,spec)
    checked_files(prior,PINNED,("panel.json","results.jsonl"))
    checked_files(cap,load(cap/"audit.json")["files"],("inserts.npy","results.jsonl"))
    checked_files(edge/"original",load(edge/"original/replay.json")["files"],("inserts.npy","results.jsonl"))
    checked_files(deferred,load(deferred/"audit.json")["files"],
                  [f"{g}/original/{f}" for g in SIZES for f in FILES])
    live,replay,summary = (load(out/(s+".json")) for s in ("live","replay","summary"))
    names = {f"{g}/{n}" for g,sizes in SIZES.items() for n in sizes}
    files = replay["files"]
    expected = {k+"/"+f for k in names for f in FILES}
    require(live["records"].keys()==replay["records"].keys()==names and live["files"].keys()==expected
            and files=={**live["files"],"live.json":digest(out/"live.json")},"work coverage")
    checked_files(out,files,expected|{"live.json"})
    checked_files(out,summary["files"],("qualification.json","live.json","replay.json"))
    panel = load(prior/"panel.json")
    keys = groups(panel)
    interval = intervals(panel,keys["old"])
    refs = {k:r["Flat"] for k,r in read_log(prior/"results.jsonl",requests(SCALES)).items()}
    reports = {g:review(g,src,deferred,out,panel,keys,refs,gate,live["records"],replay["records"],
                        summary[g],interval) for g,src in (("Cheap",cap),("Path",edge/"original"))}
    passed = reports["Cheap"]["passed"]
    require(summary["passed"] is passed and (summary["seed"],summary["draws"])==(SEED,DRAWS),
            "decision or bootstrap settings")
    files.update({k:digest(out/k) for k in ("qualification.json","replay.json","summary.json")})
    save(out/"audit.json",dict(files=files,queries=len(refs)+Q,seed=SEED,draws=DRAWS,
                               passed=passed,**reports))


if __name__=="__main__":
    if len(sys.argv)!=7:
        sys.exit("usage: python -m e5_memory.walk_audit PRIOR CAP EDGE DEFERRED OUT SPEC")
    run(*map(Path,sys.argv[1:]))
