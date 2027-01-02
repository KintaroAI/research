"""F659. Construct label-blind pools and save decisions before evaluation.

All case indices and block numbers are zero-based. All paragraph addresses,
both original and pooled, start at one. A repeated local record retains its
multiplicity even if another case supplies exactly the same passage.
"""
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from .audit import load, log, require, save
from .expand_rank import cost as original_cost, summary
from .flat import cache
from .links import prepare
from .links_gate import build
from .links_rank import visible
from .model import digest
from .slots import ARMS, OLD, READS, select


def pools(rows):
    """Pool by shuffled row index only. Preserve original paragraph identities."""
    indices = np.random.default_rng(659).permutation(len(rows))
    tie = np.random.default_rng(660)
    blocks, maps = [], [None]*len(rows)
    for b,group in enumerate(np.array_split(indices,max(1,len(rows)//8))):
        cases = group.tolist()
        sources, unique, local = [], {}, {}
        for i in cases:
            counts = Counter()
            local[i] = []
            for p,record in enumerate(rows[i][2],1):
                key = record,counts[record]
                counts[record] += 1
                if key not in unique:
                    unique[key] = len(sources)
                    sources.append([i,p])
                local[i].append(unique[key])
        order = tie.permutation(len(sources))
        inverse = np.argsort(order)+1
        blocks.append(dict(cases=cases,sources=[sources[j] for j in order]))
        for i in cases:
            maps[i] = dict(case=rows[i][0],block=b,addresses=inverse[local[i]].tolist())
    return dict(seed=659,tie_seed=660,blocks=blocks,maps=maps)


def panels(rows,manifest):
    groups = manifest["blocks"]
    require(sorted(i for g in groups for i in g["cases"])==list(range(len(rows))),
            "missing or repeated history")
    archives = [tuple(rows[i][2][p-1] for i,p in g["sources"]) for g in groups]
    combined = []
    for i,((case,question,records),m) in enumerate(zip(rows,manifest["maps"],strict=True)):
        b = m["block"]
        corpus = archives[b]
        ids = m["addresses"]
        require(m["case"]==case and i in groups[b]["cases"] and len(set(ids))==len(ids)
                and all(1<=j<=len(corpus) for j in ids) and
                tuple(corpus[j-1] for j in ids)==tuple(records),"source map or multiplicity")
        combined.append((case,question,corpus))
    yield "original",rows
    yield "pooled",combined


def cost(records,prepared,row):
    bill = original_cost(records,prepared,row)
    for a in ARMS:
        if a not in OLD:
            bill["returned"][a] = sum(len(records[i-1].encode()) for i in row["ranking"][a])
    for arm in READS:
        offer = row["offers"][arm]
        matches = row[arm]["matches"]
        active = offer["pick"] is not None
        bill[arm].update(free_trigger=int(active), free_shift_match=int(offer["shift"] in matches),
                         free_rank_match=int(offer["rank"] in matches),
                         free_rank_collision=int(active and offer["rank"]==offer["pick"]))
    return bill


def rank(bank,question,records,reverse=False):
    start = perf_counter_ns()
    index = build(bank,records)
    stamp = perf_counter_ns()
    prepared = prepare(records)
    ready = perf_counter_ns()
    response = index.ask(question,len(records))
    end = perf_counter_ns()
    row,times = select(prepared,question,response["ranking"],reverse)
    row["reads"] = response["reads"]
    times.update(build=stamp-start,titles=ready-stamp,search=end-ready)
    return row,times,cost(records,prepared,row)


def previous(row,bill,before,charge):
    require(all(row[k]==v for k,v in before.items() if k!="ranking") and
            {a:row["ranking"][a] for a in OLD}==before["ranking"],(row["case"],"F645 decisions"))
    for key,v in charge.items():
        actual = bill[key]
        if isinstance(v,dict):
            actual = {k:actual[k] for k in v}
        require(actual==v,(row["case"],key,"F645 charge"))


def run(vectors,flat,sources,links,expand,out,spec):
    from .slots_gate import verify

    verify(vectors,flat,sources,links,expand,out,spec)
    rows = list(visible(sources/"musique"/"musique_ans_v1.0_dev.jsonl"))
    require(len(rows)==2417 and not (out/"pools.json").exists(),"input size or existing manifest")
    bank = cache(str(vectors))
    manifest = pools(rows)
    save(out/"pools.json",manifest)
    pin = digest(out/"pools.json")
    before = list(log(expand/"ranks.jsonl"))
    charges = load(expand/"work.json")["cost"]
    require(len(before)==len(charges)==len(rows),"F645 coverage")
    for name,cases in panels(rows,manifest):
        costs,times = [],[]
        path = out/(name+".jsonl")
        with path.open("x") as f:
            for i,(case,q,records) in enumerate(cases):
                row,clock,bill = rank(bank,q,records,reverse=bool(i%2))
                row["case"] = case
                if name=="original":
                    previous(row,bill,before[i],charges[i])
                print(json.dumps(row,separators=(",",":"),allow_nan=False),file=f)
                costs.append(bill)
                times.append(clock)
        report = summary(costs,times)
        for a in READS:
            work = report[a]
            require(work["anchor_reads"]==work["second_reads"]==len(rows) and
                    work["question_checks"]==work["anchor_checks"]==work["second_checks"] and
                    work["free_trigger"]>=work["trigger"],(name,a,"exposure"))
        require(pin==digest(out/"pools.json"),"manifest changed")
        save(out/(name+"_work.json"),dict(ranks_sha256=digest(path),pools_sha256=pin,
                                          cost=costs,timing_ns=times,summary=report))
        print(name,report,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
