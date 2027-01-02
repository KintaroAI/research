"""F659. Reconstruct the pooled archives, slot choices and evidence from frozen files.

Reuse the independent F626 and F645 replay helpers for the original policies.
Neither the F659 ranker nor the scorer is imported by this audit.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from . import expand_audit as old
from . import links_audit as base
from .audit import load, log, require, save
from .expand_audit import same
from .graph_audit import digest


READS = ("Follow","Parallel")
FREE = ("FreeFollow","FreeParallel")
ARMS = (*old.ARMS,*(k+s for k in FREE for s in ("","Shift","Rank","Rotate")))
TESTS = ("Follow","Parallel","FreeFollowShift","FreeFollowRank","FreeFollowRotate")
PAIRS = ([(FREE[0],a) for a in (*TESTS,"Link",FREE[1])] +
         [(FREE[1],a) for a in ("Parallel","Follow","FreeParallelShift","FreeParallelRank",
                                "FreeParallelRotate","Link")] + old.PAIRS)
PANELS = ("original","pooled")
GROUPS = {"all":2417,"primary":1165,"2":1252,"3":760,"4":405}
FILES = {"qualification.json","pools.json",*(p+ext for p in PANELS for ext in
         (".jsonl","_work.json","_scores.jsonl"))}
TIMES = old.STAGES|{"credit","free"}


def pooled(visible,manifest):
    """Recreate the shuffled block order including repeated occurrences in one case."""
    n = len(visible)
    count = max(1,n//8)
    size,left = divmod(n,count)
    ids = iter(np.random.default_rng(659).permutation(n).tolist())
    rng = np.random.default_rng(660)
    require(set(manifest)=={"seed","tie_seed","blocks","maps"} and
            (manifest["seed"],manifest["tie_seed"])==(659,660) and
            len(manifest["blocks"])==count and len(manifest["maps"])==n,"pool layout")
    archives = []
    for b,record in enumerate(manifest["blocks"]):
        cases = [next(ids) for _ in range(size+(b<left))]
        first,origins = {},{}
        for i in cases:
            # Each new occurrence within a history needs its own address. An occurrence
            # with the same byte sequence and ordinal in another history can reuse it.
            local = defaultdict(list)
            for j,text in enumerate(visible[i][2],1):
                locations = local[text.encode()]
                key = text.encode(),len(locations)
                locations.append(j)
                first.setdefault(key,[i,j])
                origins[i,j] = key
        keys = list(first)
        order = [keys[j] for j in rng.permutation(len(keys))]
        same(record,dict(cases=cases,sources=[first[k] for k in order]),(b,"source IDs"))
        archive = [s.decode() for s,_ in order]
        addresses = {k:j for j,k in enumerate(order,1)}
        used = set()
        for i in cases:
            case,_,records = visible[i]
            mapping = [addresses[origins[i,j]] for j in range(1,len(records)+1)]
            same(manifest["maps"][i],dict(case=case,block=b,addresses=mapping),(case,"pool map"))
            require(len(set(mapping))==len(records) and [archive[j-1] for j in mapping]==list(records),
                    (case,"source identity or multiplicity"))
            used.update(mapping)
        require(used==set(range(1,len(archive)+1)),(b,"unused pooled address"))
        archives.append(archive)
    return archives


def predict(case,question,records,index,bank):
    """Only the query and archived source strings determine the choice."""
    order,reads = base.flat_order(question,records,index,bank)
    first = base.replay(question,records,order)
    first.update(order=order,reads=reads,case=case)
    row = old.expand(records,first)
    link = row["ranking"]["Link"]
    names = [base.title(text) for text in records]
    evidence = {names[i-1] for i in (order[0],*first["asked"],*first["linked"])}-{""}
    credit = [i for i in link[1:] if names[i-1] in evidence]
    allowed = set(link[1:])-set(credit) or set(link[1:])
    drop = next(i for i in reversed(order) if i in allowed)
    other = link[1+link.index(drop)%3]
    row.update(credit=credit,drop=drop,other=other,offers={})
    pool = row["pool"]
    for a in READS:
        matches = row[a]["matches"]
        offer = row["offers"][a] = dict(pick=None,shift=None,rank=None)
        if matches and len(pool)>=2:
            pick = matches[0]
            rotated = pool[len(pool)//2:]+pool[:len(pool)//2]
            offer.update(pick=pick,rank=pool[0],shift=rotated[pool.index(pick)])
            require(offer["shift"]!=pick and not set(offer.values()).intersection(link),
                    (case,a,"fresh nominee"))
        for field,v in offer.items():
            require(row[a][field]==(None if row["victim"] is None else v),(case,a,"locked pick"))
        for suffix,field in (("","pick"),("Rank","rank"),("Shift","shift"),("Rotate","pick")):
            victim = other if suffix=="Rotate" else drop
            result = list(link)
            if offer[field] is not None:
                result[link.index(victim)] = offer[field]
            row["ranking"]["Free"+a+suffix] = result
    require(set(row["ranking"])==set(ARMS) and all(len(set(r))==len(r)==4 and r[0]==order[0]
            for r in row["ranking"].values()),(case,"returned addresses"))
    cost = old.work(records,row)
    for a,offer in row["offers"].items():
        matches = row[a]["matches"]
        cost[a].update(free_trigger=int(offer["pick"] is not None),
                       free_shift_match=int(offer["shift"] in matches),
                       free_rank_match=int(offer["rank"] in matches),
                       free_rank_collision=int(offer["rank"] is not None and offer["rank"]==offer["pick"]))
    return row,cost,names


def unchanged(row,cost,rank,work):
    """Compare all F645 decisions and every non-time field against the pinned originals."""
    first = {k:v for k,v in row.items() if k not in ("credit","drop","other","offers")}
    first["ranking"] = {a:first["ranking"][a] for a in old.ARMS}
    same(first,rank,(row["case"],"F645 rank and read choices"))
    bill = {**cost,"returned":{a:cost["returned"][a] for a in old.ARMS}}
    for a in READS:
        bill[a] = {k:v for k,v in cost[a].items() if not k.startswith("free_")}
    same(bill,work,(row["case"],"F645 charges"))


def bill(totals,times):
    require(len(times)==len(totals)==2417 and all(t.keys()==TIMES and
            all(type(v) is int and v>=0 for v in t.values()) for t in times),"elapsed times")
    result = {}
    for k,values in totals[0].items():
        if type(values) is int:
            result[k] = sum(t[k] for t in totals)
        else:
            result[k] = {c:sum(t[k][c] for t in totals) for c in values}
    result["us"] = {k:np.percentile([v[k]/1000 for v in times],[50,95]).tolist()
                    for k in TIMES}
    return result


def components(rows):
    """Connected components by shared questions or any directed nomination.

    Traverse the entire panel before computing any support-count subgroup.
    """
    members = defaultdict(list)
    index = []
    for i,r in enumerate(rows):
        labels = {(r["question"],)} | {tuple(k) for k in r["nominations"].values() if k is not None}
        for key in labels:
            members[key].append(i)
        index.append(labels)
    done = set()
    for i in range(len(rows)):
        if i in done:
            continue
        fringe = [i]
        while fringe:
            j = fringe.pop()
            if j in done:
                continue
            done.add(j)
            rows[j]["component"] = i
            for label in index[j]:
                fringe.extend(members.pop(label,()))
    require(len(done)==len(rows) and not members,"connected components")


def mark(raw,row,names,mapping=None):
    """Join labels by local address. The translated graph retains decomposition order."""
    support,edges = base.labels(raw)
    graph = old.read_graph(raw,set(support),edges)
    block = None
    if mapping is not None:
        addresses = mapping["addresses"]
        block = mapping["block"]
        support = [addresses[i-1] for i in support]
        graph = [(addresses[i-1],addresses[j-1]) for i,j in graph]
    gold = set(support)
    require(len(gold)==len(support) and all(not gold.issubset(support[:j]+support[j+1:])
            for j in range(len(support))),"support multiplicity or deletion")
    rankings = row["ranking"]
    selected = {a:set(ids) for a,ids in rankings.items()}
    link = selected["Link"]
    anchor,runner = row["order"][:2]
    scores,changes = {},{}
    for arm,ids in rankings.items():
        positions = [j for j,i in enumerate(ids,1) if i in gold]
        scores[arm] = dict(all=int(len(positions)==len(gold)),any=int(bool(positions)),
                           first=int(1 in positions),recall=len(positions)/len(gold),
                           rr=1/positions[0] if positions else 0)
        new = selected[arm]
        add,drop = new-link,link-new
        altered = {"broken":[],"completed":[]}
        for edge in sorted(graph):
            before,after = set(edge)<=link,set(edge)<=new
            if before!=after:
                altered["completed" if after else "broken"].append(edge)
        changes[arm] = dict(added=sorted(add&gold),displaced=sorted(drop&gold),
                            inserted=sorted(add),removed=sorted(drop),**altered)
    miss = not gold<=link
    pool = row["pool"]
    def feasible(drop,options):
        needed = gold-(link-{drop})
        return miss and drop in link and len(pool)>1 and len(needed)==1 and needed.issubset(options)
    flags = dict(anchor_miss=anchor not in gold,entrant=row["entrant"] is not None,
                 saturated=row["victim"] is None,blocked=len(gold.union(row["protected"]))>4,
                 miss=miss,switch=selected["Follow"]!=selected["Parallel"],
                 free_switch=selected["FreeFollow"]!=selected["FreeParallel"],
                 open_repair=any(feasible(i,pool) for i in link-{anchor}))
    nominations = {}
    for a in READS:
        source = row[a]["source"]
        offered = row["offers"][a]["pick"]
        nominations[a] = None if offered is None else [names[source-1],names[offered-1]]
        for arm,key in ((a,"victim"),("Free"+a,"drop")):
            victim = row[key]
            active = link!=selected[arm]
            changed = changes[arm]
            if active:
                require(changed["removed"]==[victim] and changed["inserted"]==[offered],
                        (arm,"inconsistent released slot or offer"))
            duplicate = active and bool(names[victim-1]) and any(
                names[victim-1]==names[j-1] for j in link-{victim})
            won = gold<=selected[arm]
            diagnostic = dict(trigger=active,repair=feasible(victim,pool),
                    matched_repair=feasible(victim,row[a]["matches"]),fixed=miss and won,
                    broke=not miss and not won,saturated=active and flags["saturated"],
                    drop_gold=active and victim in gold,drop_runner=active and victim==runner,
                    drop_source=active and victim==source,duplicate_title=duplicate,
                    pick_gold=active and offered in gold)
            require(not diagnostic["fixed"] or diagnostic["matched_repair"],"repair feasibility")
            flags.update({arm+"_"+k:v for k,v in diagnostic.items()})
    return dict(case=row["case"],ranking=rankings,gold=support,links=graph,scores=scores,
                anchor_title=names[anchor-1],
                question=" ".join(base.words(raw["question"])),block=block,nominations=nominations,
                flags={k:int(v) for k,v in flags.items()},changes=changes)


def bootstrap(labels,delta,seed):
    """Resample whole units directly, including every copy of a repeated unit."""
    first = dict.fromkeys(labels)
    units = {k:i for i,k in enumerate(first)}
    n = len(units)
    index = [units[k] for k in labels]
    by_unit = np.column_stack((np.bincount(index),
               *(np.bincount(index,weights=v) for v in delta.T))).astype(np.int32)
    rng = np.random.default_rng(seed)
    draws = np.empty((20000,delta.shape[1]),np.float64)
    for j in range(0,len(draws),100):
        sums = by_unit[rng.integers(n,size=(100,n))].sum(axis=1)
        draws[j:j+100] = sums[:,1:]/sums[:,:1]
    return np.percentile(100*draws,[2.5,97.5],axis=0).T.tolist()


def group(rows,inference):
    """Compare winners by case and directed pair, keeping each source ID distinct."""
    n = len(rows)
    fields = ("component","question") if rows[0]["block"] is None else ("component","question","block")
    frequency = {k:Counter(r[k] for r in rows) for k in fields}
    labels = {k:[r[k] for r in rows] for k in fields}
    largest = {k:max(v.values()) for k,v in frequency.items()}
    mentioned = defaultdict(set)
    for i,r in enumerate(rows):
        for pair in r["nominations"].values():
            if pair is not None:
                mentioned[tuple(pair)].add(i)
    repeated = {p:s for p,s in mentioned.items() if len(s)>1}
    spread = dict(largest=largest,distinct_pairs=len(mentioned),repeated_pairs=len(repeated),
                  largest_pair=max((len(s) for s in mentioned.values()),default=0))

    cases = [r["case"] for r in rows]
    flags = Counter()
    for r in rows:
        flags.update(r["flags"])
    wins,hits,chosen,totals,changes = {},{},{},{},{}
    for a in ARMS:
        chosen[a] = [set(r["ranking"][a]) for r in rows]
        hits[a] = [set(r["gold"])&c for c,r in zip(chosen[a],rows,strict=True)]
        wins[a] = {i for i,h in enumerate(hits[a]) if len(h)==len(rows[i]["gold"])}
        totals[a] = dict(n=n,all=len(wins[a]),any=sum(bool(h) for h in hits[a]),
                         supports=sum(map(len,hits[a])),
                         first=sum(rows[i]["ranking"][a][0] in h for i,h in enumerate(hits[a])))
        changes[a] = {k:sum(len(r["changes"][a][k]) for r in rows)
                      for k in rows[0]["changes"][a]}
    effects,paired = {},{}
    for a,b in PAIRS:
        plus,minus = wins[a]-wins[b],wins[b]-wins[a]
        net = len(plus)-len(minus)
        moved = {i for i in range(n) if chosen[a][i]!=chosen[b][i]}
        links = {p for p,idx in mentioned.items() if moved&idx}
        paths = {(rows[i]["anchor_title"],*p) for p in links for i in mentioned[p]&moved}
        deciding = []
        for pair,idx in repeated.items():
            without = len(plus-idx)-len(minus-idx)
            if net and net*without<=0:
                deciding.append(dict(pair=pair,questions=len(idx),without=without))
        item = dict(gained=len(plus),lost=len(minus),common=len(wins[a]&wins[b]),net=net,
                    gained_ids=[cases[i] for i in sorted(plus)],lost_ids=[cases[i] for i in sorted(minus)],
                    added=sum(len(hits[a][i]-hits[b][i]) for i in moved),
                    displaced=sum(len(hits[b][i]-hits[a][i]) for i in moved),
                    changed=len(moved),changed_units={k:len({rows[i][k] for i in moved}) for k in fields},
                    distinct_pairs=len(links),distinct_paths=len(paths),deciding_pairs=deciding,
                    point_pp=100*net/n)
        paired.setdefault(a,{})[b] = item
        effects[a,b] = np.array([int(i in plus)-int(i in minus) for i in range(n)])
    interaction = effects["FreeFollow","Follow"]-effects["FreeParallel","Parallel"]
    net = int(interaction.sum())
    crossed = dict(net=net,point_pp=100*net/n)
    if inference:
        table = np.column_stack([*effects.values(),interaction])
        sections = [paired[a][b] for a,b in effects]+[crossed]
        for key,values in labels.items():
            limits = bootstrap(values,table,645 if key=="question" else 659)
            for result,bounds in zip(sections,limits,strict=True):
                result.setdefault("ci95_pp",{})[key] = bounds
    return dict(n=n,clusters={k:len(v) for k,v in frequency.items()},totals=totals,
                flags=dict(flags),changes=changes,paired=paired,interaction=crossed,concentration=spread)


def earlier(groups,prior):
    """F645 question-only intervals and all original denominators remain unchanged."""
    require(groups["all"]["flags"]["entrant"]==467 and groups["4"]["flags"]["blocked"]==299 and
            groups["primary"]["flags"]["switch"]==44,"F645 opportunity counts")
    for name,saved in prior.items():
        current = groups[name]
        require(current["clusters"]["question"]==saved["clusters"] and current["n"]==saved["n"] and
                all(current["totals"][a]==saved["totals"][a] for a in old.ARMS),
                (name,"F645 clusters or outcomes"))
        for a,b in old.PAIRS:
            pair = current["paired"][a][b]
            check = saved["paired"][a][b]
            expected = {k:(pair[k]["question"] if k=="ci95_pp" else pair[k]) for k in check}
            same(expected,check,(name,a,b,"F645 paired comparison"))


def verdict(groups):
    tests = groups["primary"]["paired"]["FreeFollow"]
    scoped = [(tests[b],label) for b in TESTS for label in ("component","block")]
    positive = min(p["ci95_pp"][k][0] for p,k in scoped)>0
    few = min(p["changed_units"][k] for p,k in scoped)<2
    totals = groups["all"]["totals"]
    safe = totals["FreeFollow"]["all"]>=totals["Link"]["all"]
    return dict(positive=positive,retained=safe,inconclusive=few,passed=positive and safe and not few)


def storage(archives,index):
    """Count each distinct archive once, retaining within-history duplicates."""
    totals = Counter(archives=len(archives),records=0,source_bytes=0,title_bytes=0,windows=0)
    for archive in archives:
        for text in archive:
            start,end = index[sha256(("passage: "+text).encode()).hexdigest()]
            totals.update(records=1,windows=end-start,source_bytes=len(text.encode()),
                          title_bytes=len(text.partition("\n")[0].encode()))
    return dict(totals,vector_bytes=3072*totals["windows"],owner_bytes=8*totals["windows"])


def panel(name,public,visible,archives,manifest,index,bank,expand,out,files):
    pooled_case = name=="pooled"
    work = load(out/(name+"_work.json"))
    require(work["ranks_sha256"]==files[name+".jsonl"] and
            work["pools_sha256"]==files["pools.json"],(name,"ranking or pool changed"))
    schedule = zip(log(public),visible,log(out/(name+".jsonl")),work["cost"],strict=True)
    if not pooled_case:
        original = zip(log(expand/"ranks.jsonl"),load(expand/"work.json")["cost"],
                       log(expand/"scores.jsonl"),strict=True)
    rows = []
    for i,(raw,(case,question,local),rank,cost) in enumerate(schedule):
        mapping = manifest["maps"][i] if pooled_case else None
        records = archives[mapping["block"]] if pooled_case else local
        predicted,values,names = predict(case,question,records,index,bank)
        same(predicted,rank,(name,case,"offer, victim or selection"))
        same(values,cost,(name,case,"title checks and byte charges"))
        row = mark(raw,predicted,names,mapping)
        if not pooled_case:
            old_rank,old_bill,old_score = next(original)
            unchanged(predicted,values,old_rank,old_bill)
            for k in ("case","gold","links"):
                same(row[k],old_score[k],(case,k,"prior evidence"))
            same({a:row["scores"][a] for a in old.ARMS},old_score["scores"],(case,"F645 scores"))
        rows.append(row)
    require(pooled_case or next(original,None) is None,"extra F645 record")
    components(rows)
    for computed,reported in zip(rows,log(out/(name+"_scores.jsonl")),strict=True):
        same(computed,reported,(name,computed["case"],"evidence, changes, labels or clustering"))
    edges = sum(len(r["links"]) for r in rows)
    require(edges==3987 and len({r["case"] for r in rows})==len(rows)==2417 and
            Counter(len(r["gold"]) for r in rows)=={2:1252,3:760,4:405},"group membership or graph")
    charges = bill(work["cost"],work["timing_ns"])
    same(charges,work["summary"],(name,"work summary"))
    stored = storage(archives if pooled_case else [r[2] for r in visible],index)
    if not pooled_case:
        require(stored["windows"]==48320 and stored["records"]==48315 and
                charges["Follow"]["second_checks"]==42084,"F645 exposure")
    for key in READS:
        c = charges[key]
        require(c["windows"]==charges["Follow"]["windows"] and
                c["anchor_reads"]==c["second_reads"]==len(rows) and
                c["question_checks"]==c["anchor_checks"]==c["second_checks"] and
                c["free_trigger"]>=c["trigger"],(name,key,"body reads or triggers"))
    groups = {}
    for key,n in GROUPS.items():
        batch = [r for r in rows if key=="all" or key==str(len(r["gold"])) or
                 (key=="primary" and len(r["gold"])>2)]
        require(n==len(batch),(key,"group size"))
        groups[key] = group(batch,key in ("primary","3","4"))
    if not pooled_case:
        earlier(groups,load(expand/"summary.json")["groups"])
    print(name,"verified",len(rows),"histories,",charges["Follow"]["windows"],
          "window scores and",edges,"dependencies",flush=True)
    return dict(groups=groups,storage=stored,work=charges,edges=edges,missing=0,over_budget=0)


def run(vectors,flat,sources,links,expand,out,spec):
    from .slots_gate import verify
    proof = verify(vectors,flat,sources,links,expand,out,spec)
    public,inputs = old.source_hashes(vectors,flat,sources,links,spec,load(expand/"qualification.json"))
    inputs["expand"] = digest(expand/"audit.json")
    require(inputs["expand"]==proof["expand"],"prior admission")
    files = {k:digest(out/k) for k in sorted(FILES)}
    summary_hash = digest(out/"summary.json")
    saved = load(out/"summary.json")
    same(files,saved["files"],"frozen scores and work")
    mapping = load(out/"pools.json")
    visible = [(r["id"],r["question"],[p["title"]+"\n"+p["paragraph_text"]
                for p in r["paragraphs"]]) for r in log(public)]
    require(len(visible)==2417 and sum(len(v[2]) for v in visible)==48315 and
            sum(len(set(s.partition("\n")[0] for s in records))<len(records)
                for _,_,records in visible)==proof["collisions"],"original coverage or title collision")
    archives = pooled(visible,mapping)
    index = load(vectors/"index.json")
    bank = np.load(vectors/"vectors.npy",mmap_mode="r",allow_pickle=False)
    report = {}
    for name in PANELS:
        checked = panel(name,public,visible,archives,mapping,index,bank,expand,out,files)
        for k,v in checked["groups"].items():
            same(v,saved[name]["groups"][k],(name,k,"statistics or intervals"))
        same(checked,saved[name],(name,"panel, work or storage"))
        report[name] = checked
    result = verdict(report["pooled"]["groups"])
    expected = dict(**report,seed=659,question_seed=645,draws=20000,files=files,decision=result,
                    passed=result["passed"],map_bytes=(out/"pools.json").stat().st_size)
    same(expected,saved,"primary decision")
    files["summary.json"] = summary_hash
    require(all(digest(out/k)==v for k,v in files.items()),"outputs changed during audit")
    save(out/"audit.json",dict(expected,inputs=inputs,files=files))
    print("F659 independent audit",result,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
