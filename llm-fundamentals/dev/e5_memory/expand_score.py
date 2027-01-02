"""F645. Join official supports and directed dependencies only to frozen predictions."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from memory_eval import metrics, musique

from .audit import load, log, require, save
from .campaign import verify
from .expand import ARMS, READS
from .expand_gate import PIN, sources
from .links import words
from .links_score import edges
from .model import digest

PAIRS = {"Follow": ("Link","Parallel","FollowShift","FollowRank"),
         "Parallel": ("Link","ParallelShift","ParallelRank")}
SEED, DRAWS = 645, 20000


def check(case, row, old, cost):
    """Bind each prediction to the admitted F626 addresses and its recorded work."""
    ranks = row["ranking"]
    key = case.id
    require(key==row["case"]==old["case"] and
            all(row[k]==old[k] for k in ("order","reads","eligible","linked","asked")) and
            ranks["Link"]==old["ranking"]["Link"] and set(ranks)==set(ARMS), (key,"F626"))
    order = row["order"]
    n = len(case.records)
    require(sorted(order)==list(range(1,n+1)),(key,"address order"))
    for a,rank in ranks.items():
        require(len(rank)==len(set(rank))==4 and rank[0]==order[0] and
                all(type(i) is int and 1<=i<=n for i in rank) and
                cost["returned"][a]==sum(len(case.records[i-1].encode()) for i in rank),
                (key,a,"return"))
    link = ranks["Link"]
    for a in READS:
        trace, work = row[a],cost[a]
        source = row["entrant"] if a=="Follow" and row["entrant"] is not None else order[1]
        require(source==trace["source"] and work["windows"]==row["reads"] and
                work["anchor_reads"]==work["second_reads"]==1 and
                work["question_checks"]==work["anchor_checks"]==work["second_checks"]
                ==len(row["eligible"]), (key,a,"exposure"))
        active = trace["pick"] is not None
        require(active==bool(trace["matches"] and row["victim"] is not None and len(row["pool"])>=2)
                and active==work["trigger"],(key,a,"trigger"))
        for suffix, field in (("","pick"),("Shift","shift"),("Rank","rank")):
            new = trace[field]
            require((new in row["pool"] if active else new is None) and
                    ranks[a+suffix]==[new if active and j==row["victim"] else j for j in link],
                    (key,a,field,"substitution"))


def diagnose(row, gold, graph, bodies):
    rank = row["ranking"]
    link = set(rank["Link"])
    anchor, runner = row["order"][:2]
    entrant, victim = row["entrant"], row["victim"]
    pick = row["Follow"]["pick"]
    miss = not gold<=link
    can_swap = victim is not None and len(row["pool"])>=2

    def repair(candidates):
        return int(miss and can_swap and any(gold <= (link-{victim})|{j} for j in candidates))

    chain = (gold<=set(rank["Follow"]) and not gold<=set(rank["Parallel"]) and
             (anchor,entrant) in graph and (entrant,pick) in graph)
    flags = dict(anchor_gold=int(anchor in gold), entrant=int(entrant is not None),
                 saturated=int(victim is None), blocked=int(len(gold.union(row["protected"]))>4),
                 duplicate=int(entrant is not None and bodies[entrant-1]==bodies[runner-1]),
                 switch=int(pick!=row["Parallel"]["pick"]), miss=int(miss),
                 repair=repair(row["pool"]), chain=int(chain))
    require(flags["switch"]==int(set(rank["Follow"])!=set(rank["Parallel"])) and
            (not flags["switch"] or (flags["entrant"] and not flags["duplicate"])),
            "invalid source comparison")
    for a in READS:
        read = row[a]
        flags[a+"_duplicate"] = int(bodies.count(bodies[read["source"]-1])>1)
        flags[a+"_match"] = int(bool(read["matches"]))
        flags[a+"_trigger"] = int(read["pick"] is not None)
        flags[a+"_good"] = int(read["pick"] in gold)
        flags[a+"_repair"] = repair(read["matches"])
        require(not (miss and gold<=set(rank[a])) or flags[a+"_repair"], (a,"repair bound"))

    def covered(selected):
        return {(i,j) for i,j in graph if i in selected and j in selected}

    before = covered(link)
    flat = set(row["order"][:4])
    changes = {}
    for a,addresses in rank.items():
        selected = set(addresses)
        added = (selected-link) & gold
        after = covered(selected)
        changes[a] = dict(added=sorted(added), displaced=sorted((link-selected) & gold),
                          restored=sorted(added & flat), broken=sorted(before-after),
                          completed=sorted(after-before))
        require(not flags["blocked"] or not gold<=selected, (a,"protected capacity"))
    return flags, changes


def score(raw, row, old, cost):
    case = musique.convert(raw)
    check(case,row,old,cost)
    q, = case.queries
    gold = set(q.support)
    graph = edges(raw)
    require(len(set(graph))==len(graph) and all({i,j}<=gold for i,j in graph),
            (case.id,"dependencies"))
    bodies = [p["paragraph_text"] for p in raw["paragraphs"]]
    flags,changes = diagnose(row,gold,graph,bodies)
    scores = {a:metrics.score(q,rank,{}) for a,rank in row["ranking"].items()}
    return dict(case=case.id, gold=q.support, ranking=row["ranking"], links=graph,
                cluster=words(q.text), scores=scores, flags=flags, changes=changes)


def totals(rows):
    result = {}
    for arm in ARMS:
        counts = {k:sum(r["scores"][arm][k] for r in rows) for k in ("all","any","first")}
        hits = sum(len(set(r["gold"]).intersection(r["ranking"][arm])) for r in rows)
        result[arm] = dict(n=len(rows),supports=hits,**counts)
    return result


def intervals(cluster, delta):
    """Sample whole question clusters, keeping their actual question multiplicities."""
    table = np.zeros((max(cluster)+1,1+delta.shape[1]),dtype=np.int64)
    np.add.at(table[:,0],cluster,1)
    np.add.at(table[:,1:],cluster,delta)
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(DRAWS//200):
        sums = table[rng.integers(0,len(table),(200,len(table)))].sum(1)
        samples.append(sums[:,1:]/sums[:,:1])
    return np.quantile(np.concatenate(samples)*100,[.025,.975],axis=0).T


def summarize(rows,primary=False):
    groups = {}
    cluster = [groups.setdefault(r["cluster"],len(groups)) for r in rows]
    counts = totals(rows)
    pairs = [(a,b) for a in READS for b in PAIRS[a]]
    delta = np.array([[r["scores"][a]["all"]-r["scores"][b]["all"] for a,b in pairs]
                      for r in rows])
    ci = intervals(cluster,delta) if primary else None
    paired = {a:{} for a in READS}
    for j,(a,b) in enumerate(pairs):
        v = delta[:,j]
        gained,lost = int((v>0).sum()),int((v<0).sum())
        added = sum(len((set(r["ranking"][a])-set(r["ranking"][b])).intersection(r["gold"]))
                    for r in rows)
        displaced = counts[b]["supports"]+added-counts[a]["supports"]
        pair = dict(gained=gained,lost=lost,common=counts[a]["all"]-gained,net=gained-lost,
                    added=added,displaced=displaced)
        if primary:
            pair["ci95_pp"] = ci[j].tolist()
        paired[a][b] = pair
    flags,by_flag = {},{}
    for k in rows[0]["flags"]:
        chosen = [r for r in rows if r["flags"][k]]
        flags[k] = len(chosen)
        by_flag[k] = totals(chosen)
    changes = {a:{k:sum(len(r["changes"][a][k]) for r in rows)
                  for k in rows[0]["changes"][a]} for a in ARMS}
    return dict(n=len(rows),clusters=len(groups),totals=counts,paired=paired,
                flags=flags,by_flag=by_flag,changes=changes)


def decision(groups):
    primary = groups["primary"]
    pairs = primary["paired"]["Follow"]
    positive = all(v["ci95_pp"][0]>0 for v in pairs.values())
    retained = groups["all"]["totals"]["Follow"]["all"]>=835
    opportunities = primary["flags"]["switch"]
    chain = primary["flags"]["chain"]
    lost = pairs["Parallel"]["lost"]
    passed = positive and retained and opportunities>0
    return dict(positive=positive,retained=retained,opportunities=opportunities,
                gains_with_chain=chain,losses=lost,inconclusive=opportunities==0,
                passed=passed,chain_specific=passed and chain>lost)


def run(vectors,flat,root,links,out,spec):
    require(verify(out,spec)["reference"]==PIN,"qualification")
    path = sources(vectors,flat,root,links)
    ranks = out/"ranks.jsonl"
    work = load(out/"work.json")
    frozen = digest(ranks)
    cost_hash = digest(out/"work.json")
    require(frozen==work["ranks_sha256"],"changed rankings")
    rows = [score(*parts) for parts in zip(log(path),log(ranks),log(links/"ranks.jsonl"),
                                           work["cost"],strict=True)]
    graph = sum(len(r["links"]) for r in rows)
    require(len(rows)==len({r["case"] for r in rows})==2417 and graph==3987 and
            Counter(len(r["gold"]) for r in rows)=={2:1252,3:760,4:405},"F626 coverage")
    groups = {"all":summarize(rows),
              "primary":summarize([r for r in rows if len(r["gold"])>=3],primary=True)}
    for n in (2,3,4):
        groups[str(n)] = summarize([r for r in rows if len(r["gold"])==n])
    require(groups["all"]["clusters"]==2410 and groups["all"]["flags"]["entrant"]==467 and
            groups["all"]["totals"]["Link"]==load(links/"summary.json")["totals"]["Link"] and
            [groups[k]["totals"]["Link"]["all"] for k in ("all","2","3","4")]
            ==[835,692,134,9],"F626 Link")
    outcome = decision(groups)
    require(digest(ranks)==frozen and digest(out/"work.json")==cost_hash,"prediction drift")
    with (out/"scores.jsonl").open("x") as sink:
        for r in rows:
            print(json.dumps({k:v for k,v in r.items() if k!="cluster"},allow_nan=False),file=sink)
    save(out/"summary.json",dict(ranks_sha256=frozen,work_sha256=cost_hash,
                                 scores_sha256=digest(out/"scores.jsonl"),seed=SEED,draws=DRAWS,
                                 missing=0,over_budget=0,edges=graph,groups=groups,
                                 decision=outcome,passed=outcome["passed"]))
    print(groups["primary"]["paired"],outcome,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
