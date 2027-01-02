"""F652 CPU audit of three traversals on each placement.

Reconstruct the final, semantic-only and equal-cost answers directly from
score logs. Replay separately certifies edges, pop orders and arithmetic.
"""
from pathlib import Path
import sys

import numpy as np

from .audit import require, save
from .graph_audit import PINNED, digest, load
from .growth_audit import addresses
from .pending_audit import changes
from .place_audit import EXACT, N, Q, checked_files, endpoint, groups, schedules


POLICIES = ("Pending","Last","Deferred")
ARMS = ("Flat",*POLICIES,"Semantic","MatchPending","MatchLast","MatchDeferred")
F649 = {"Cheap":([558,520,535,530],482), "Path":([558,521,535,537],488)}


def columns(path):
    with np.load(path,allow_pickle=False) as z:
        offsets,levels,ids,dist,events = (z[k] for k in ("offsets","levels","ids","distances","events"))
    require(offsets.dtype==np.int64 and offsets.shape==(Q+1,) and offsets[0]==0 and
            (np.diff(offsets)>0).all() and np.diff(offsets).max()<=1010 and
            levels.shape==ids.shape==dist.shape==(offsets[-1],) and
            levels.dtype==np.int8 and ids.dtype==np.int32 and dist.dtype==np.float32 and
            ids.min()>=0 and ids.max()<N and np.isfinite(dist).all() and
            events.dtype==np.int32 and events.shape==(len(ids),9) and events[:,8].min()>=-1,
            (path,"saved scores and events"))
    return offsets,levels,ids,dist,events


def baseline(row,old,i):
    current,reference = row["Pending"],old["Pending"]
    a,b = current["answer"],reference["answer"]
    require(old["i"]==row["i"]==i and a.keys()==b.keys() and a["ns"]>0 and
            all(a[k]==v for k,v in b.items() if k!="ns") and
            all(current["extra"][k]==v for k,v in reference["extra"].items()),
            (i,"F649 answer or work changed"))


def complete(ids,dist,events,work,x):
    # If a final list was interrupted, only calls from that single pop can differ.
    # A cap hit by itself does not certify an interruption.
    start,end = work["upper"],len(ids)
    stop = work["base_stops"]
    require(stop in (0,1),"base stop count")
    last = None
    if stop:
        final = int(events[:,3].argmax())
        step,before = map(int,events[final,3:5])
        require(end==work["budget"] and start<=final<before<=end and
                step+1==x["base_expansions"] and np.all(events[before:,0]==ids[final]),
                "invalid interrupted list")
        last = int(ids[final]),step,before
        end = before
    # Sorting by local ID removes within-list permutations. Equal discovery
    # parents and pop boundaries then imply equal sets at all completed pops.
    take = start+np.argsort(ids[start:end])
    return last,(ids[take],dist[take].view(np.uint32),events[take,0],events[take,3:5])


def rank(trace,i,policy,row,cut,limit=1010):
    offsets,*arrays = trace
    lo,hi = offsets[i:i+2]
    levels,ids,dist,events = (a[lo:hi] for a in arrays)
    answer,x = row[policy]["answer"],row[policy]["extra"]
    upper = answer["upper"]
    require(0<=upper<cut<=len(ids)==answer["reads"]<=answer["budget"]==limit and
            (levels[:upper]>0).all() and (levels[upper:]==0).all() and
            len(ids)-upper==len(set(ids[upper:].tolist()))==answer["base"],
            (i,policy,"route boundaries"))
    entry = (ids[:upper+1],dist[:upper+1].view(np.uint32),levels[:upper+1])
    ranked = upper+np.lexsort((ids[upper:],dist[upper:]))
    first = ranked[:4]
    full = ids[first].tolist()
    require(addresses(answer["ranking"],N,len(full)) and full==answer["ranking"] and
            dist[first].tolist()==answer["distances"],(i,policy,"final top four"))
    short = ids[ranked[ranked<cut][:4]].tolist()
    rescue = np.flatnonzero(events[:,8]>=0)
    end = int(rescue[0]) if len(rescue) else len(ids)
    require(end==x["semantic_prefix_reads"] and upper<end and
            len(rescue)==x["rescues"]==(x["chain_reads"] if policy=="Deferred" else 0),
            (i,policy,"first rescue boundary"))
    if policy=="Deferred":
        semantic = ids[ranked[ranked<end][:4]].tolist()
        require(row["semantic"]==semantic and addresses(row["semantic"],N,len(semantic)),
                (i,"semantic-only ranking"))
        boundary = None
    else:
        boundary = complete(ids,dist,events,answer,x)
    return full,short,entry,boundary


def route(trace,i,target,hit,counts):
    """Check earlier and final chronological links using arrival IDs throughout."""
    offsets,levels,ids,_,events = trace
    lo,hi = offsets[i:i+2]
    root = lo+int(np.count_nonzero(levels[lo:hi]))
    found = np.flatnonzero(ids[root:hi]==target)
    if not hit:
        counts["outside"] += int(len(found)>0)
        return False
    require(len(found)==1 and events[root,0]==-1,(i,"missing scored hit or root"))
    j = root+found[0]
    chain = []
    while j>root:
        parent = events[j,0]
        match = np.flatnonzero(ids[root:j]==parent)
        require(len(match)==1,(i,"no earlier discovery parent"))
        chain.append(abs(int(parent)-int(ids[j]))==1)
        j = root+match[0]
    counts["hit"] += 1
    counts["hops"] += len(chain)
    counts["any_chain"] += int(any(chain))
    counts["final_chain"] += int(any(chain[:1]))
    counts["earlier_chain"] += int(any(chain[1:]))
    return any(chain)


def rankings(folder,order,flat,previous,targets):
    records = load(folder/"records.json")
    traces = {a:columns(folder/(a+".npz")) for a in POLICIES}
    require(len(records)==len(flat)==len(previous)==Q, (folder,"request count"))
    ranks = {a:[] for a in ARMS}
    routes = {a:dict(hit=0,outside=0,hops=0,any_chain=0,final_chain=0,earlier_chain=0)
              for a in POLICIES}
    inverse = np.argsort(order)
    stats = dict(interrupted=0,last_changed=0,rescued=0,semantic_short=0,matched_reads=0,
                 semantic_reads=0,routes=routes,chronological_hits=[])
    for i,row in enumerate(records):
        baseline(row,previous[i],i)
        require(addresses(flat[i],N,4), (i,"flat top four"))
        ranks["Flat"].append(flat[i])
        cut = min(int(t[0][i+1]-t[0][i]) for t in traces.values())
        expected = dict(reads=cut)
        for a,trace in traces.items():
            full,matched,entry,boundary = rank(trace,i,a,row,cut)
            if a=="Pending":
                shared,prior = entry,boundary
            else:
                require(all(np.array_equal(p,q) for p,q in zip(shared,entry,strict=True)),
                        (i,a,"changed upper route or base entry"))
            if a=="Last":
                require(boundary[0]==prior[0] and all(
                        np.array_equal(p,q) for p,q in zip(boundary[1],prior[1],strict=True)),
                        (i,"neighbor order changed an earlier list"))
                stats["interrupted"] += int(boundary[0] is not None)
                stats["last_changed"] += int(full!=row["Pending"]["answer"]["ranking"])
            if i in targets:
                target = int(inverse[targets[i]])
                chain = route(trace,i,target,target in full,routes[a])
                if chain and a=="Pending":
                    stats["chronological_hits"].append(i)
            expected[a] = matched
            ranks[a].append(order[full].tolist())
            ranks["Match"+a].append(order[matched].tolist())
        require(row["matched"]==expected and all(addresses(row["matched"][a],N,len(expected[a]))
                for a in POLICIES),(i,"unequal work or matched ranking"))
        ranks["Semantic"].append(order[row["semantic"]].tolist())
        stats["matched_reads"] += cut
        stats["semantic_reads"] += row["Deferred"]["extra"]["semantic_prefix_reads"]
        stats["rescued"] += int(row["Deferred"]["extra"]["rescues"]>0)
        stats["semantic_short"] += int(len(row["semantic"])<4)
    return ranks,stats


def outcomes(panel,indices,label,ranks,saved):
    truth = {i:set(panel[i]["support"]) for i in indices}
    report = dict(queries=len(indices))
    require(saved.get("queries",len(indices))==len(indices), (label,"size"))
    wins = {}
    for a in ARMS:
        hits = {i for i in indices if truth[i].issubset(ranks[a][i])}
        if a=="Flat":
            exact = hits
            require(len(exact)==EXACT[label], (label,"denominator"))
        wins[a] = hits
        item = dict(all=len(hits),kept=len(hits&exact),lost=len(exact-hits),gained=len(hits-exact),
                    any=sum(bool(truth[i].intersection(ranks[a][i])) for i in indices),
                    distinct=len({p for i in hits for p in truth[i]}),
                    overlap=sum(len(set(ranks[a][i]).intersection(ranks["Flat"][i])) for i in indices),
                    same_set=sum(set(ranks[a][i])==set(ranks["Flat"][i]) for i in indices),
                    same_order=sum(ranks[a][i]==ranks["Flat"][i] for i in indices),
                    same_first=sum(ranks[a][i][0]==ranks["Flat"][i][0] for i in indices))
        require(all(saved[a][k]==v for k,v in item.items()), (label,a,"counts"))
        report[a] = item
    return report,wins


def intersection(trials,saved):
    exact = trials["original"]["Flat"]
    require(len(trials)==4 and all(w["Flat"]==exact for w in trials.values()), "changed eligibility")
    common,shared = {},{}
    for a in ARMS:
        sets = [w[a] for w in trials.values()]
        all_hits = set.intersection(*sets)
        shared[a] = all_hits&exact
        hist = [0]*5
        for i in exact:
            hist[sum(i in w for w in sets)] += 1
        item = dict(all=len(all_hits),kept=len(shared[a]),union=len(exact)-hist[0],hist=hist)
        require(all(saved[a][k]==item[k] for k in ("kept","all")), (a,"intersection"))
        common[a] = item
    return common,shared


def intervals(panel,old):
    names = sorted({panel[i]["article"] for i in old})
    require(len(old)==638 and len(names)==43,"old groups")
    weights = np.random.default_rng(652).multinomial(43,[1/43]*43,20000)

    def tally(ids):
        return np.bincount([names.index(panel[i]["article"]) for i in ids],minlength=43)

    def check(after,before,exact,saved):
        require(after<=exact and before<=exact and exact<=set(old) and len(exact)==580,"eligibility")
        plus,minus = after-before,before-after
        den = weights@tally(exact)
        require(den.min()>0,"empty replicate")
        ci = np.percentile((weights@(tally(plus)-tally(minus)))/den,[2.5,97.5])
        value = (len(plus)-len(minus))/580
        require(saved["articles"]==43 and saved["point"]==value and len(saved["ci95"])==2 and
                np.allclose(saved["ci95"],ci,atol=1.e-12,rtol=0), "paired decision")
        return dict(point=value,ci95=ci.tolist(),articles=43,gained=len(plus),lost=len(minus),
                    retained=len(after&before))
    return check


def review(g,pending,out,plans,panel,keys,flat,proof,summary,paired):
    placements = {}
    wins = {k:{} for k in keys}
    require(summary["placements"].keys()==plans.keys(), (g,"placements"))
    targets = {i:panel[i]["support"][0] for i in keys["old"] if panel[i]["support"][0] in flat[i]}
    for name,order in plans.items():
        previous = load(pending/g/name/"records.json")
        ranks,counts = rankings(out/g/name,order,flat,previous,targets)
        item = placements[name] = dict(counts=counts)
        saved = summary["placements"][name]
        for label,ids in keys.items():
            item[label],wins[label][name] = outcomes(panel,ids,label,ranks,saved[label])
        changes(wins["old"][name],"Deferred","Pending",saved["changes"])
        exact = wins["old"][name]["Flat"]
        losses = exact & (wins["old"][name]["Pending"]-wins["old"][name]["Deferred"])
        item["chain_losses"] = len(losses.intersection(counts["chronological_hits"]))
        require(item["chain_losses"]==saved["chain_losses"] and exact==targets.keys(),
                (name,"chronological links on losses"))
        cost = saved["cost"]
        require(counts["matched_reads"]==cost["matched"]["total"] and
                counts["semantic_reads"]==cost["semantic"]["total"],(name,"cutoff work"))
        for a,values in counts["routes"].items():
            reported = cost[a]["routes"]
            require(all(v==reported.get(k,0) for k,v in values.items()), (name,a,"discovery paths"))
        pos = np.argsort(order)
        wrong = {a:sum(panel[i]["support"][0] in pos[ranks[a][i]] for i in exact) for a in ARMS}
        if name=="original":
            require(all(wrong[a]==item["old"][a]["kept"] for a in ARMS),"unchanged mapping")
        else:
            require(wrong["Flat"]==proof["damaged"][name]<=.05*len(exact),"wrong address control")
        item["untranslated"] = wrong
    common,sets = {},{}
    for label,trials in wins.items():
        common[label],sets[label] = intersection(trials,summary["common"][label])
    old = sets["old"]
    base = [v["old"]["Pending"]["kept"] for v in placements.values()]
    require((base,len(old["Pending"]))==F649[g], (g,"published F649 results"))
    effects = {}
    floor = True
    for arm,field,prefix in (("","changes",""),("Match","matched","matched_")):
        target = arm+"Deferred"
        changes(old,target,arm+"Pending",summary[field])
        kept = {k:v["old"][target]["kept"] for k,v in placements.items()}
        floor &= min(kept.values())>=522 and kept["original"]>=558
        for ref in ("Pending","Last"):
            name = prefix+"vs_"+ref.lower()
            effects[name] = paired(old[target],old[arm+ref],old["Flat"],summary[name])
    passed = floor and min(x["ci95"][0] for x in effects.values())>0
    require(summary["passed"] is passed,(g,"decision"))
    print(g,[p["old"]["Deferred"]["kept"] for p in placements.values()],
          "shared",len(old["Deferred"]),effects,"passed",passed,flush=True)
    return dict(placements=placements,common=common,passed=passed,**effects)


def run(prior,stock,cap,dual,place,edge,pending,out,spec,archive):
    from .deferred_gate import verify
    proof = verify(prior,stock,cap,dual,place,edge,pending,out,spec,archive)
    checked_files(prior,PINNED,("panel.json","results.jsonl"))
    flat = [r["Flat"]["ranking"] for r in endpoint(prior,True)]
    panel = load(prior/"panel.json")
    keys,plans = groups(panel),schedules(dual)
    paired = intervals(panel,keys["old"])
    summary = load(out/"summary.json")
    if "first" not in summary["Cheap"]["common"]:
        del keys["first"]
    checked_files(pending,load(pending/"audit.json")["files"],
                  [f"{g}/{o}/records.json" for g in F649 for o in plans])
    names = {f"{g}/{o}/{f}" for g in F649 for o in plans
             for f in ("records.json","Pending.npz","Last.npz","Deferred.npz")}
    files = load(out/"replay.json")["files"]
    checked_files(out,files,names|{"live.json"})
    audits = {g:review(g,pending,out,plans,panel,keys,flat,proof,summary[g],paired) for g in F649}
    files.update({p:digest(out/p) for p in ("qualification.json","replay.json","summary.json")})
    save(out/"audit.json",dict(files=files,queries=8*Q,seed=652,draws=20000,**audits))


if __name__=="__main__":
    if len(sys.argv)!=11:
        sys.exit("usage: python -m e5_memory.deferred_audit PRIOR STOCK CAP DUAL PLACE EDGE PENDING OUT SPEC ARCHIVE")
    run(*map(Path,sys.argv[1:]))
