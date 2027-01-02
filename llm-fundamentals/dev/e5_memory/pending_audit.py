"""F649. Rerank frozen score streams and recompute placement and paired decisions.

The replay stage separately verifies distances, edge traversal and physical work.
This audit consumes calls and old endpoint results without the search or scorer.
"""
from pathlib import Path
import sys

import numpy as np

from .audit import require, save
from .graph_audit import PINNED, digest, load
from .growth_audit import addresses
from .place_audit import EXACT, N, Q, checked_files, endpoint, groups, schedules

POLICIES = ("Pending","Shift")
ARMS = ("Flat","Base",*POLICIES,"MatchPending","MatchShift")
BASELINES = {"Cheap":([545,514,519,517],458), "Path":([549,509,520,527],460)}


def columns(path):
    with np.load(path,allow_pickle=False) as z:
        offsets,levels,ids,dist = (z[k] for k in ("offsets","levels","ids","distances"))
    require(offsets.dtype==np.int64 and offsets.shape==(Q+1,) and offsets[0]==0
            and (np.diff(offsets)>=4).all() and np.diff(offsets).max()<=1010
            and levels.shape==ids.shape==dist.shape==(offsets[-1],)
            and levels.dtype==np.int8 and ids.dtype==np.int32 and dist.dtype==np.float32
            and ids.min()>=0 and ids.max()<N and np.isfinite(dist).all(), (path,"scores"))
    return offsets,levels,ids,dist


def rerank(trace,i,item,base,cut):
    offsets,*arrays = trace
    lo,hi = offsets[i:i+2]
    levels,ids,dist = [a[lo:hi] for a in arrays]
    answer,extra = item["answer"],item["extra"]
    end = extra["prefix_reads"]
    active = np.flatnonzero(levels==0)
    require(base["reads"]==end and end<=cut<=len(ids)==answer["reads"] and
            len(active)==len(set(ids[active].tolist()))==answer["base"] and
            len(ids)-len(active)==answer["upper"]==base["upper"] and
            base["base"]==end-base["upper"] and (active<end).sum()==base["base"]>=4,
            (i,"entry, prefix or cap"))
    # Sort the whole base once. Restrict this order by original call index for each cutoff.
    ranked = active[np.lexsort((ids[active],dist[active]))]
    for count,saved in ((end,base),(len(ids),answer)):
        first = ranked[ranked<count][:4]
        require(addresses(saved["ranking"],N,4) and ids[first].tolist()==saved["ranking"] and
                dist[first].tolist()==saved["distances"], (i,"top four",count))
    prefix = (levels[:end],ids[:end],dist[:end].view(np.uint32))
    return prefix,ids[ranked[:4]].tolist(),ids[ranked[ranked<cut][:4]].tolist()


def rankings(folder,order,flat,previous):
    records = load(folder/"records.json")
    traces = {a:columns(folder/(a+".npz")) for a in POLICIES}
    require(len(records)==len(flat)==len(previous)==Q, (folder,"record count"))
    ranks = {a:[] for a in ARMS}
    for i,row in enumerate(records):
        base = previous[i]["Bound"]
        require(row["i"]==i and addresses(flat[i],N,4), (folder,i,"alignment"))
        ranks["Flat"].append(flat[i])
        ranks["Base"].append(order[base["ranking"]].tolist())
        cut = min(int(t[0][i+1]-t[0][i]) for t in traces.values())
        expected = dict(reads=cut,additional=cut-base["reads"])
        prefixes = []
        for a,trace in traces.items():
            prefix,full,truncated = rerank(trace,i,row[a],base,cut)
            prefixes.append(prefix)
            ranks[a].append(order[full].tolist())
            ranks["Match"+a].append(order[truncated].tolist())
            expected[a] = truncated
        require(row["matched"]==expected and
                all(np.array_equal(p,q) for p,q in zip(*prefixes,strict=True)),
                (folder,i,"different call prefix or unequal work"))
    return ranks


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
    weights = np.random.default_rng(649).multinomial(43,[1/43]*43,20000)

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


def changes(won,a,b,saved):
    post,pre = (won[k]&won["Flat"] for k in (a,b))
    require(saved==dict(gained=sorted(post-pre),lost=sorted(pre-post),common=sorted(pre&post)),
            (a,b,"changed identities"))


def diagnosis(folder,order,panel,ranks,exact,saved):
    doc = load(folder/"paths.json")
    rows = doc.pop("rows")
    require(doc==saved and [r["i"] for r in rows]==sorted(exact),"diagnostic coverage")
    for row in rows:
        i,target = row["i"],row["target"]
        require(0<=target<N and order[target]==panel[i]["support"][0],(i,"diagnostic address"))
        for phase,arm in (("prefix","Base"),("pending","Pending")):
            entry = row[phase]
            require(order[entry["ranking"]].tolist()==ranks[arm][i]
                    and entry["hit"] is (target in entry["ranking"]), (i,phase,"diagnostic answer"))


def review(g,cap,place,edge,out,plans,panel,keys,flat,proof,summary,paired):
    placements = {}
    wins = {k:{} for k in keys}
    require(summary["placements"].keys()==plans.keys(), (g,"placements"))
    for name,order in plans.items():
        original = name=="original"
        source = edge/name if g=="Path" else cap if original else place/name
        previous = endpoint(source,source==cap)
        ranks = rankings(out/g/name,order,flat,previous)
        item = placements[name] = {}
        for label,ids in keys.items():
            saved = summary["placements"][name][label]
            item[label],wins[label][name] = outcomes(panel,ids,label,ranks,saved)
        pos = np.argsort(order)
        exact = wins["old"][name]["Flat"]
        changes(wins["old"][name],"Pending","Base",summary["placements"][name]["changes"])
        diagnosis(out/g/name,order,panel,ranks,exact,summary["placements"][name]["diagnosis"])
        wrong = {a:sum(panel[i]["support"][0] in pos[ranks[a][i]] for i in exact) for a in ARMS}
        if original:
            require(all(wrong[a]==item["old"][a]["kept"] for a in ARMS),"unchanged mapping")
        else:
            require(wrong["Flat"]==proof["damaged"][name]<=.05*len(exact),"wrong address control")
        item["untranslated"] = wrong
    common,sets = {},{}
    for label,trials in wins.items():
        common[label],sets[label] = intersection(trials,summary["common"][label])
    old = sets["old"]
    base = [v["old"]["Base"]["kept"] for v in placements.values()]
    require((base,len(old["Base"]))==BASELINES[g], (g,"published results"))
    changes(old,"Pending","Base",summary["changes"])
    changes(old,"MatchPending","MatchShift",summary["matched"])
    primary = paired(old["Pending"],old["Base"],old["Flat"],summary["vs_base"])
    control = paired(old["MatchPending"],old["MatchShift"],old["Flat"],summary["vs_shift"])
    retained = [p["old"]["Pending"]["kept"] for p in placements.values()]
    passed = min(retained)>=522 and min(primary["ci95"][0],control["ci95"][0])>0
    require(summary["passed"] is passed,(g,"decision"))
    print(g,retained,"shared",len(old["Pending"]),primary,control,"passed",passed,flush=True)
    return dict(placements=placements,common=common,vs_base=primary,vs_shift=control,passed=passed)


def run(prior,stock,cap,dual,place,edge,out,spec,archive):
    from .pending_gate import verify
    proof = verify(prior,stock,cap,dual,place,edge,out,spec,archive)
    checked_files(prior,PINNED,("panel.json","results.jsonl"))
    flat = [r["Flat"]["ranking"] for r in endpoint(prior,True)]
    panel = load(prior/"panel.json")
    keys,plans = groups(panel),schedules(dual)
    paired = intervals(panel,keys["old"])
    summary = load(out/"summary.json")
    if "first" not in summary["Cheap"]["common"]:
        del keys["first"]
    audits = {g:review(g,cap,place,edge,out,plans,panel,keys,flat,proof,summary[g],paired)
              for g in BASELINES}
    names = {f"{g}/{o}/{f}" for g in BASELINES for o in plans
             for f in ("records.json","Pending.npz","Shift.npz","paths.json")}
    files = load(out/"replay.json")["files"]
    checked_files(out,files,names|{"live.json"})
    files.update({p:digest(out/p) for p in ("qualification.json","replay.json","summary.json")})
    save(out/"audit.json",dict(files=files,queries=8*Q,seed=649,draws=20000,**audits))


if __name__=="__main__":
    if len(sys.argv)!=10:
        sys.exit("usage: python -m e5_memory.pending_audit PRIOR STOCK CAP DUAL PLACE EDGE OUT SPEC ARCHIVE")
    run(*map(Path,sys.argv[1:]))
