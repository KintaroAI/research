"""F645. Freeze visible-only selections, schedules and timing before scoring."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from .audit import log, require, save
from .campaign import verify
from .expand import ARMS, READS, select
from .expand_gate import PIN, sources as inputs
from .flat import cache
from .links import prepare, words
from .links_gate import build
from .links_rank import visible
from .model import digest


def cost(records, prepared, row):
    # Offline accounting on already selected inputs, outside the retrieval timing.
    sizes = [len(record.encode()) for record in records]
    returned = {k:sum(sizes[i-1] for i in row["ranking"][k]) for k in ARMS}
    bills = dict(source_bytes=sum(sizes), title_bytes=sum(len(r.partition("\n")[0].encode())
                                                        for r in records), returned=returned)
    anchor = prepared[row["order"][0]-1][1]
    n = len(row["eligible"])
    shared = dict(windows=row["reads"], addresses=len(records), checks=len(records)-1,
                  question_checks=n, anchor_checks=n, second_checks=n,
                  anchor_reads=1, second_reads=1, anchor_bytes=len(anchor.encode()),
                  anchor_tokens=len(words(anchor).split()))
    for key in READS:
        trace = row[key]
        body = prepared[trace["source"]-1][1]
        active = trace["pick"] is not None
        bills[key] = dict(shared, second_bytes=len(body.encode()),
                          second_tokens=len(words(body).split()), trigger=int(active),
                          shift_match=int(trace["shift"] in trace["matches"]),
                          rank_match=int(trace["rank"] in trace["matches"]),
                          rank_collision=int(active and trace["rank"] == trace["pick"]))
    return bills


def rank(bank, question, records, reverse=False):
    start = perf_counter_ns()
    index = build(bank, records)
    stamp = perf_counter_ns()
    prepared = prepare(records)
    ready = perf_counter_ns()
    response = index.ask(question, len(records))
    end = perf_counter_ns()
    row, times = select(prepared, question, response["ranking"], reverse)
    row["reads"] = response["reads"]
    times.update(build=stamp-start, titles=ready-stamp, search=end-ready)
    return row, times, cost(records, prepared, row)


def summary(costs, timings):
    sums = {k:sum(c[k] for c in costs) for k in ("source_bytes","title_bytes")}
    for key in ("returned", *READS):
        sums[key] = {k:sum(c[key][k] for c in costs) for k in costs[0][key]}
    us = {k:np.quantile([t[k]/1000 for t in timings], [.5,.95]).tolist() for k in timings[0]}
    return dict(**sums, us=us)


def run(vectors, flat, sources, links, out, spec):
    raw = inputs(vectors, flat, sources, links)
    require(verify(out, spec)["reference"] == PIN, "F626 reference")
    bank = cache(str(vectors))
    path = out/"ranks.jsonl"
    costs, timings = [], []
    with path.open("x") as sink:
        baseline = log(links/"ranks.jsonl")
        for i, ((name, question, records), old) in enumerate(zip(visible(raw), baseline, strict=True)):
            row, times, bill = rank(bank, question, records, reverse=bool(i%2))
            row["case"] = name
            require(all(row[k] == old[k] for k in ("case","order","reads","eligible","linked","asked"))
                    and row["ranking"]["Link"] == old["ranking"]["Link"], (name,"F626 replay"))
            print(json.dumps(row, allow_nan=False), file=sink)
            costs.append(bill)
            timings.append(times)
    report = summary(costs, timings)
    expected = dict(windows=48320, addresses=48315, checks=45898, question_checks=42084,
                    anchor_checks=42084, second_checks=42084, anchor_reads=2417, second_reads=2417,
                    anchor_bytes=1125224)
    for key in READS:
        require(all(report[key][k] == v for k,v in expected.items()), (key, "schedule"))
    save(out/"work.json", dict(ranks_sha256=digest(path), cost=costs, timing_ns=timings,
                               summary=report))
    print(report, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit("usage: python -m e5_memory.expand_rank VECTORS FLAT SOURCES LINKS OUT SPEC")
    run(*map(Path, sys.argv[1:]))
