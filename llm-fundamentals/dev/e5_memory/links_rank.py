"""F626 freeze selected addresses before using support labels or decompositions."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from .audit import log, require, save
from .campaign import verify
from .flat import cache
from .links import ARMS, choose, prepare
from .links_gate import HASH, build, inputs
from .model import digest


def visible(path):
    for row in log(path):
        yield (row["id"], row["question"], tuple(
            p["title"]+"\n"+p["paragraph_text"] for p in row["paragraphs"]))


def rank(bank, question, records):
    start = time.perf_counter_ns()
    system = build(bank, records)
    stamp = time.perf_counter_ns()
    prepared = prepare(records)
    ready = time.perf_counter_ns()
    flat = system.ask(question,4)
    clock = time.perf_counter_ns()
    scored = system.ask(question,len(records))
    search = time.perf_counter_ns()
    order = scored["ranking"]
    selection = choose(prepared, question, order)
    end = time.perf_counter_ns()
    require(len(set(order)) == len(records) and flat["ranking"] == order[:4], "flat")
    link, shift = (selection["ranking"][a] for a in ("Link","Shift"))
    require(all(len(set(v))==4 and v[0]==order[0] for v in selection["ranking"].values())
            and [x for x in link if x in order[:4]] == [x for x in shift if x in order[:4]]
            and all((x==y or (x not in order[:4] and y not in order[:4])) for x,y in zip(link,shift)),
            "unmatched intervention")
    times = dict(build=stamp-start, titles=ready-stamp, flat=clock-ready,
                 full_order=search-clock, follow=end-search, combined=end-clock)
    cost = dict(addresses=len(records), checks=len(order)-1,
                names=len(selection["eligible"]), anchor_bytes=len(prepared[order[0]-1][1].encode()),
                title_bytes=sum(len(r.partition("\n")[0].encode()) for r in records),
                source_bytes=sum(len(r.encode()) for r in records),
                returned={a:sum(len(records[i-1].encode()) for i in selection["ranking"][a]) for a in ARMS})
    return dict(**selection,order=order,reads=scored["reads"]),times,cost


def run(vectors, flat, sources, out, spec):
    raw = inputs(vectors,flat,sources)
    require(verify(out,spec)["inputs"] == HASH, "qualification")
    bank = cache(str(vectors))
    path = out/"ranks.jsonl"
    timings, costs = [], []
    with path.open("x") as sink:
        for name, question, records in visible(raw):
            row, timing, cost = rank(bank, question, records)
            print(json.dumps(dict(case=name,**row)), file=sink)
            timings.append(timing)
            costs.append(cost)
    require(len(costs)==2417 and sum(r["checks"] for r in costs)==45898, "costs")
    summary = dict(sums={k:sum(r[k] for r in costs) for k in costs[0] if k!="returned"},
                   returned={k:sum(r["returned"][k] for r in costs) for k in ARMS},
                   us={k:np.quantile([v[k]/1000 for v in timings],[.5,.95]).tolist()
                       for k in timings[0]})
    save(out/"work.json", dict(ranks_sha256=digest(path), summary=summary,
                               timing_ns=timings,cost=costs))
    print(summary,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
