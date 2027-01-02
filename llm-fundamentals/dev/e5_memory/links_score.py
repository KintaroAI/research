"""Evidence scoring after the ranking file is frozen. Keep graph annotations here."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np
from memory_eval import musique, metrics

from .audit import load, log, require, save
from .campaign import verify
from .links import ARMS, words
from .links_gate import HASH, inputs
from .model import digest

OTHERS = ("Flat", "Question", "Shift")


def edges(raw):
    address = {p["idx"]:i for i,p in enumerate(raw["paragraphs"],1)}
    steps, result = [], []
    for part in raw["question_decomposition"]:
        dst = address[part["paragraph_support_idx"]]
        for source in map(int,re.findall(r"#(\d+)",part["question"])):
            require(0 < source <= len(steps), "forward reference")
            result.append((steps[source-1],dst))
        steps.append(dst)
    return result


def explain(row, gold, graph):
    rank = row["ranking"]
    anchor = row["order"][0]
    flat = set(rank["Flat"])
    selected = set(rank["Link"])
    entering = selected - flat
    forward = {b for a,b in graph if a == anchor}
    reverse = {a for a,b in graph if b == anchor}
    linked = set(row["linked"])
    gained = gold <= selected and not gold <= flat
    lost = gold <= flat and not gold <= selected
    ideal = gold <= (flat | linked)
    return dict(edges=len(graph), anchor_gold=int(anchor in gold),
                possible=int(len(gold|{anchor})<=4),
                linked=int(bool(linked)), promotions=len(entering),
                membership=int(bool(entering)), changed=int(rank["Flat"] != rank["Link"]),
                collision=len(entering.intersection(rank["Shift"])),
                same_shift=int(bool(entering) and selected==set(rank["Shift"])),
                forward_available=len(forward), reverse_available=len(reverse),
                forward_named=len(forward & linked), reverse_named=len(reverse & linked),
                forward_entrants=len(forward & entering), reverse_entrants=len(reverse & entering),
                good_entrants=len(entering & gold), removed_good=len((flat-selected) & gold),
                valid_anchor_gain=int(gained and anchor in gold),
                valid_anchor_loss=int(lost and anchor in gold),
                forward_gain=int(gained and bool(entering & forward)),
                reverse_gain=int(gained and bool(entering & reverse)),
                ideal_extra=int(ideal and not gold <= flat and len(gold|{anchor})<=4))


def totals(rows):
    report = {}
    for arm in ARMS:
        counts = Counter()
        for r in rows:
            s = r["scores"][arm]
            counts.update({k:s[k] for k in ("all","any","first")})
            counts["supports"] += len(set(r["ranking"][arm]).intersection(r["gold"]))
        report[arm] = dict(counts,n=len(rows))
    return report


def paired(rows):
    group = defaultdict(list)
    for r in rows:
        group[r["cluster"]].append(r)
    def diff(r):
        return [r["scores"]["Link"]["all"] - r["scores"][a]["all"] for a in OTHERS]
    delta = np.array([diff(r) for r in rows])
    table = np.array([[len(cluster), *np.sum([diff(r) for r in cluster],axis=0)]
                      for cluster in group.values()])
    rng = np.random.default_rng(626)
    samples = []
    for _ in range(100):
        sums = table[rng.integers(0,len(group),(200,len(group)))].sum(1)
        samples.append(sums[:,1:]/sums[:,:1])
    ci = np.quantile(np.concatenate(samples)*100,[.025,.975],axis=0)
    return {a:dict(gained=int((v>0).sum()), lost=int((v<0).sum()),
                   net=int(v.sum()), ci95_pp=ci[:,i].tolist(), clusters=len(group))
            for i,(a,v) in enumerate(zip(OTHERS,delta.T))}


def run(vectors,flat,sources,out,spec):
    path = inputs(vectors,flat,sources)
    require(verify(out,spec)["inputs"] == HASH, "inputs")
    ranks = out/"ranks.jsonl"
    work = load(out/"work.json")
    require(digest(ranks)==work["ranks_sha256"], "changed rankings")
    rows, graph = [], Counter()
    for raw,row,cost in zip(log(path),log(ranks),work["cost"],strict=True):
        case = musique.convert(raw)
        q, = case.queries
        require(row["case"] == case.id and len(q.support)<=4 and q.support, "coverage")
        gold = set(q.support)
        dep = edges(raw)
        counts = explain(row,gold,dep)
        graph.update(counts)
        scores = {a:metrics.score(q,row["ranking"][a],{}) for a in ARMS}
        require(all(len(row["ranking"][a])==len(set(row["ranking"][a]))==4
                    and cost["returned"][a]==sum(len(case.records[j-1].encode())
                                               for j in row["ranking"][a]) for a in ARMS),
                "invalid addresses")
        rows.append(dict(case=case.id, gold=q.support, scores=scores, links=dep,
                         cluster=words(q.text), changes=counts, ranking=row["ranking"]))
    require(len(rows)==2417 and graph["edges"]==3987,"graph")
    strata = {n:totals([r for r in rows if len(r["gold"])==n]) for n in (2,3,4)}
    by_anchor = {k:totals([r for r in rows if r["changes"]["anchor_gold"] == k]) for k in (0,1)}
    pairs = paired(rows)
    report = dict(ranks_sha256=digest(ranks), totals=totals(rows), strata=strata,
                  by_anchor=by_anchor, paired=pairs, dependencies=graph, missing=0,
                  over_budget=0, passed=all(c["ci95_pp"][0]>0 for c in pairs.values()))
    save(out/"summary.json",report)
    with (out/"scores.jsonl").open("w") as sink:
        for r in rows:
            print(json.dumps({k:v for k,v in r.items() if k!="cluster"}),file=sink)
    print(report["totals"],pairs,graph)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
