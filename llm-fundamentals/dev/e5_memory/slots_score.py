"""F659. Score both frozen rankings by designated paragraph identity.

Use no support or dependency labels when forming the directed-title components.
Each pooled address maps to evidence via the original history's occurrence map.
"""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from memory_eval import metrics, musique

from .audit import load, log, require, save
from .expand_score import PAIRS as LOCKED
from .links import title_key, words
from .links_rank import visible
from .links_score import edges
from .model import digest
from .slots import ARMS, OLD, READS
from .slots_rank import panels


SEED, QUESTION_SEED, DRAWS = 659,645,20000
PANELS = ("original","pooled")
COUNTS = {"all":2417,"primary":1165,"2":1252,"3":760,"4":405}
PRIMARY = ("Follow","Parallel","FreeFollowShift","FreeFollowRank","FreeFollowRotate")
PAIRS = {**LOCKED, "FreeFollow":(*PRIMARY,"Link","FreeParallel"),
         "FreeParallel":("Parallel","Follow","FreeParallelShift","FreeParallelRank",
                         "FreeParallelRotate","Link")}
CONTRASTS = [(a,b) for a,refs in PAIRS.items() for b in refs]


def frozen(out):
    names = ["pools.json","qualification.json"]
    for name in PANELS:
        names.extend((name+".jsonl",name+"_work.json"))
    files = {k:digest(out/k) for k in names}
    work = {name:load(out/(name+"_work.json")) for name in PANELS}
    for name,doc in work.items():
        require(doc["ranks_sha256"]==files[name+".jsonl"] and doc["pools_sha256"]==files["pools.json"]
                and len(doc["cost"])==len(doc["timing_ns"])==2417,(name,"frozen choices"))
    return files,work


def components(rows):
    """Transitive closure over all rows, including those outside a later stratum."""
    parent = list(range(len(rows)))
    first = {}
    def root(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i,r in enumerate(rows):
        keys = [(r["question"],)]+[tuple(pair) for pair in r["nominations"].values() if pair is not None]
        for key in keys:
            a,b = root(i),root(first.setdefault(key,i))
            parent[max(a,b)] = min(a,b)
    for i,r in enumerate(rows):
        r["component"] = root(i)


def diagnose(row,gold,titles,graph):
    ranks = row["ranking"]
    link = ranks["Link"]
    keep = set(link)
    anchor,runner = row["order"][:2]
    missing = gold-keep
    def repair(victim,options):
        return bool(len(missing)==1 and len(row["pool"])>=2 and victim in keep and
                    victim not in gold and missing.issubset(options))
    flags = dict(anchor_miss=anchor not in gold,entrant=row["entrant"] is not None,
                 saturated=row["victim"] is None,blocked=len(gold|set(row["protected"]))>4,
                 miss=bool(missing),switch=set(ranks["Follow"])!=set(ranks["Parallel"]),
                 free_switch=set(ranks["FreeFollow"])!=set(ranks["FreeParallel"]),
                 open_repair=any(repair(i,row["pool"]) for i in link[1:]))
    for name in READS:
        for free in (False,True):
            a = "Free"+name if free else name
            victim = row["drop"] if free else row["victim"]
            pick = (row["offers"][name] if free else row[name])["pick"]
            trigger = pick is not None
            expected = [pick if trigger and j==victim else j for j in link]
            require(expected==ranks[a] and trigger==(keep!=set(expected)),(row["case"],a,"trigger"))
            same = trigger and bool(titles[victim-1]) and any(
                j!=victim and titles[j-1]==titles[victim-1] for j in link)
            fixed = bool(missing) and gold.issubset(expected)
            matched = repair(victim,row[name]["matches"])
            possible = repair(victim,row["pool"])
            require(fixed<=matched<=possible<=flags["open_repair"],(row["case"],a,"repair bounds"))
            details = dict(trigger=trigger,repair=possible,matched_repair=matched,fixed=fixed,
                           broke=not missing and not gold.issubset(expected),
                           saturated=trigger and flags["saturated"],drop_gold=trigger and victim in gold,
                           drop_runner=trigger and victim==runner,
                           drop_source=trigger and victim==row[name]["source"],
                           duplicate_title=same,pick_gold=pick in gold)
            flags.update({a+"_"+k:v for k,v in details.items()})
    changes = {}
    before = {e for e in graph if set(e)<=keep}
    for name,addresses in ranks.items():
        selected = set(addresses)
        incoming,outgoing = selected-keep,keep-selected
        after = {e for e in graph if set(e)<=selected}
        require(len(incoming)==len(outgoing)<=1,(row["case"],name,"multiple replacements"))
        changes[name] = dict(inserted=sorted(incoming),removed=sorted(outgoing),
                             added=sorted(incoming&gold),displaced=sorted(outgoing&gold),
                             completed=sorted(after-before),broken=sorted(before-after))
    return {k:int(v) for k,v in flags.items()},changes


def score(raw,visible_case,row,bill,mapping):
    case = musique.convert(raw)
    q, = case.queries
    key,question,records = visible_case
    n = len(records)
    require(case.id==row["case"]==key and q.text==question and
            sorted(row["order"])==list(range(1,n+1)) and set(row["ranking"])==set(ARMS),
            (key,"input or order"))
    if mapping is None:
        block,ids = None,list(range(1,n+1))
    else:
        block,ids = mapping["block"],mapping["addresses"]
        require(mapping["case"]==key,(key,"wrong pool"))
    require(len(ids)==len(set(ids))==len(case.records) and
            all(1<=j<=n for j in ids) and tuple(records[j-1] for j in ids)==case.records,
            (key,"passage identity"))
    gold = tuple(ids[j-1] for j in q.support)
    query = replace(q,at=n,support=gold)
    graph = [(ids[a-1],ids[b-1]) for a,b in edges(raw)]
    require(len(set(graph))==len(graph) and all(set(e)<=set(gold) for e in graph),(key,"dependencies"))
    ranks = row["ranking"]
    scores = {}
    sizes = [len(t.encode()) for t in records]
    titles = [title_key(t.partition("\n")[0]) for t in records]
    for a,rank in ranks.items():
        require(len(rank)==len(set(rank))==4 and rank[0]==row["order"][0] and
                all(type(i) is int and 1<=i<=n for i in rank) and
                bill["returned"][a]==sum(sizes[j-1] for j in rank),(key,a,"returned addresses"))
        scores[a] = metrics.score(query,rank,{})
    nominations = {}
    for a in READS:
        trace,cost = row[a],bill[a]
        offer = row["offers"][a]
        pick = offer["pick"]
        require(cost["windows"]==row["reads"] and cost["addresses"]==n and
                cost["anchor_reads"]==cost["second_reads"]==1 and
                cost["question_checks"]==cost["anchor_checks"]==cost["second_checks"]==len(row["eligible"])
                and cost["trigger"]==int(trace["pick"] is not None) and
                cost["free_trigger"]==int(pick is not None),(key,a,"work and choices"))
        nominations[a] = None if pick is None else [titles[trace["source"]-1],titles[pick-1]]
    flags,changes = diagnose(row,set(gold),titles,graph)
    return dict(case=key,block=block,question=words(question),nominations=nominations,
                anchor_title=titles[row["order"][0]-1],ranking=ranks,gold=gold,links=graph,
                scores=scores,flags=flags,changes=changes)


def intervals(labels,delta,seed):
    """F645 sampling order, with question counts as the denominator in each draw."""
    ids = {}
    unit = np.array([ids.setdefault(x,len(ids)) for x in labels])
    m = len(ids)
    # Counts and signed differences are small integers, exactly representable here.
    table = np.zeros((m,1+delta.shape[1]),np.float64)
    np.add.at(table[:,0],unit,1)
    np.add.at(table[:,1:],unit,delta)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(DRAWS//200):
        selected = rng.integers(0,m,(200,m))
        weights = np.bincount((selected+np.arange(200)[:,None]*m).ravel(),minlength=200*m)
        sums = weights.reshape(200,m)@table
        samples.append(sums[:,1:]/sums[:,:1])
    return np.quantile(np.concatenate(samples)*100,[.025,.975],axis=0).T.tolist()


def concentration(rows,units):
    mentions = {}
    for i,r in enumerate(rows):
        for pair in r["nominations"].values():
            if pair is not None:
                mentions.setdefault(tuple(pair),set()).add(i)
    largest = {k:max(Counter(ids).values()) for k,ids in units.items()}
    repeats = {p:sorted(seen) for p,seen in mentions.items() if len(seen)>1}
    return dict(largest=largest,distinct_pairs=len(mentions),repeated_pairs=len(repeats),
                largest_pair=max(map(len,mentions.values()),default=0)),repeats


def comparison(rows,units,repeat,a,b,delta):
    moved,plus,minus = [],[],[]
    paths,pairs = set(),set()
    common = added = displaced = 0
    for i,r in enumerate(rows):
        x,y = set(r["ranking"][a]),set(r["ranking"][b])
        common += int(r["scores"][a]["all"] and r["scores"][b]["all"])
        if x!=y:
            moved.append(i)
            gold = set(r["gold"])
            added += len((x-y)&gold)
            displaced += len((y-x)&gold)
            for pair in r["nominations"].values():
                if pair is not None:
                    pairs.add(tuple(pair))
                    paths.add((r["anchor_title"],*pair))
        if delta[i]>0:
            plus.append(r["case"])
        elif delta[i]<0:
            minus.append(r["case"])
    net = len(plus)-len(minus)
    sensitive = []
    for pair,ids in repeat.items():
        without = net-int(delta[ids].sum())
        if net and without*net<=0:
            sensitive.append(dict(pair=pair,questions=len(ids),without=without))
    return dict(gained=len(plus),lost=len(minus),common=common,net=net,
                gained_ids=plus,lost_ids=minus,added=added,displaced=displaced,changed=len(moved),
                changed_units={k:len({ids[i] for i in moved}) for k,ids in units.items()},
                distinct_pairs=len(pairs),distinct_paths=len(paths),deciding_pairs=sensitive,
                point_pp=100*net/len(rows))


def summarize(rows,name,pooled):
    require(len(rows)==COUNTS[name],(name,"denominator"))
    units = {k:[r[k] for r in rows] for k in ("component","question")}
    if pooled:
        units["block"] = [r["block"] for r in rows]
    clusters = {k:len(set(v)) for k,v in units.items()}
    spread,repeated = concentration(rows,units)
    totals,changes,hits = {},{},{}
    for a in ARMS:
        hits[a] = np.array([r["scores"][a]["all"] for r in rows],dtype=np.int64)
        supports = sum(len(set(r["ranking"][a])&set(r["gold"])) for r in rows)
        totals[a] = dict(n=len(rows),supports=supports,
                         **{k:sum(r["scores"][a][k] for r in rows) for k in ("all","any","first")})
        changes[a] = {k:sum(len(r["changes"][a][k]) for r in rows) for k in rows[0]["changes"][a]}
    flags = {k:sum(r["flags"][k] for r in rows) for k in rows[0]["flags"]}
    effect = hits["FreeFollow"]-hits["Follow"]-hits["FreeParallel"]+hits["Parallel"]
    delta = np.column_stack([*(hits[a]-hits[b] for a,b in CONTRASTS),effect])
    paired = {a:{} for a in PAIRS}
    for j,(a,b) in enumerate(CONTRASTS):
        paired[a][b] = comparison(rows,units,repeated,a,b,delta[:,j])
    net = int(effect.sum())
    interaction = dict(net=net,point_pp=100*net/len(rows))
    if name in ("primary","3","4"):
        bounds = {k:intervals(labels,delta,QUESTION_SEED if k=="question" else SEED)
                  for k,labels in units.items()}
        for j,(a,b) in enumerate(CONTRASTS):
            paired[a][b]["ci95_pp"] = {k:v[j] for k,v in bounds.items()}
        interaction["ci95_pp"] = {k:v[-1] for k,v in bounds.items()}
    return dict(n=len(rows),clusters=clusters,totals=totals,flags=flags,changes=changes,
                paired=paired,interaction=interaction,concentration=spread)


def storage(work,mapping):
    """One record and vector allocation per address per distinct candidate archive."""
    charges = {}
    for i,bill in enumerate(work["cost"]):
        group = i if mapping is None else mapping["maps"][i]["block"]
        c = bill["Follow"]
        row = c["addresses"],bill["source_bytes"],bill["title_bytes"],c["windows"]
        require(charges.setdefault(group,row)==row,(group,"shared candidate bank"))
    records,source,titles,windows = (sum(column) for column in zip(*charges.values(),strict=True))
    require(len(charges)==(2417 if mapping is None else 302),"storage groups")
    return dict(archives=len(charges),records=records,source_bytes=source,title_bytes=titles,
                windows=windows,vector_bytes=3072*windows,owner_bytes=8*windows)


def earlier(groups,expand):
    prior = load(expand/"summary.json")["groups"]
    require(groups["all"]["flags"]["entrant"]==467 and groups["4"]["flags"]["blocked"]==299 and
            groups["primary"]["flags"]["switch"]==44,"F645 diagnostics")
    for key,g in groups.items():
        require(g["clusters"]["question"]==prior[key]["clusters"] and
                all(g["totals"][a]==prior[key]["totals"][a] for a in OLD),(key,"F645 totals"))
        for a,refs in LOCKED.items():
            for b in refs:
                pair,before = g["paired"][a][b],prior[key]["paired"][a][b]
                require(all((pair[k]["question"] if k=="ci95_pp" else pair[k])==v
                            for k,v in before.items()),(key,a,b,"F645 pairs"))


def decision(groups):
    required = [groups["primary"]["paired"]["FreeFollow"][b] for b in PRIMARY]
    units = ("component","block")
    positive = all(p["ci95_pp"][k][0]>0 for p in required for k in units)
    total = groups["all"]["totals"]
    retained = total["FreeFollow"]["all"]>=total["Link"]["all"]
    few = any(p["changed_units"][k]<2 for p in required for k in units)
    return dict(positive=positive,retained=retained,inconclusive=few,passed=positive and retained and not few)


def run(vectors,flat,sources,links,expand,out,spec):
    from .slots_gate import verify
    files,work = frozen(out)
    verify(vectors,flat,sources,links,expand,out,spec)
    require(not any((out/f).exists() for f in ("summary.json","original_scores.jsonl","pooled_scores.jsonl")),
            "fresh scoring")
    raw = sources/"musique/musique_ans_v1.0_dev.jsonl"
    mapping = load(out/"pools.json")
    reports,schedule = {},None
    for name,cases in panels(list(visible(raw)),mapping):
        pooled = name=="pooled"
        maps = mapping["maps"] if pooled else [None]*2417
        rows = [score(*parts) for parts in zip(log(raw),cases,log(out/(name+".jsonl")),
                                                work[name]["cost"],maps,strict=True)]
        components(rows)
        current = [(r["case"],r["question"],len(r["gold"])) for r in rows]
        edge_count = sum(len(r["links"]) for r in rows)
        require(len({r["case"] for r in rows})==len(rows)==2417 and edge_count==3987 and
                (schedule is None or schedule==current),(name,"history order, hops or edges"))
        schedule = current
        groups = {}
        for k in COUNTS:
            selected = [r for r in rows if k=="all" or k==str(len(r["gold"])) or
                        (k=="primary" and len(r["gold"])>=3)]
            groups[k] = summarize(selected,k,pooled)
        if not pooled:
            earlier(groups,expand)
        store = storage(work[name],mapping if pooled else None)
        reports[name] = dict(groups=groups,work=work[name]["summary"],storage=store,
                             edges=edge_count,missing=0,over_budget=0)
        target = name+"_scores.jsonl"
        with (out/target).open("x") as f:
            for r in rows:
                print(json.dumps(r,allow_nan=False,separators=(",",":")),file=f)
        files[target] = digest(out/target)
        print(name,{a:v["all"] for a,v in groups["primary"]["totals"].items()},flush=True)
    outcome = decision(reports["pooled"]["groups"])
    require(all(digest(out/f)==h for f,h in files.items()),"frozen ranks, work or labels changed")
    save(out/"summary.json",dict(**reports,files=files,seed=SEED,question_seed=QUESTION_SEED,
                                 draws=DRAWS,map_bytes=(out/"pools.json").stat().st_size,
                                 decision=outcome,passed=outcome["passed"]))
    print("F659",outcome,flush=True)


if __name__=="__main__":
    if len(sys.argv)!=8:
        sys.exit("usage: python -m e5_memory.slots_score VECTORS FLAT SOURCES LINKS EXPAND OUT SPEC")
    run(*map(Path,sys.argv[1:]))
