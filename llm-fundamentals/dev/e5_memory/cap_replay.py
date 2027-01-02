"""F639. Reload every visible prefix and rescore its bounded search traces."""
from collections import Counter
from contextlib import closing
from time import perf_counter

import numpy as np

from .audit import load, log, require, save
from .cap_index import Index, budget, height
from .graph_audit import distances
from .graph_gate import SIZES, available
from .growth import D, dot
from .model import digest


def match(saved, answer, n, i, arm):
    """Every answer and work field must replay. Durations need only be valid."""
    ids, scores, work = answer
    where = n, i, arm
    require(saved.keys() == {"ranking", "distances", *work} and
            saved["ranking"] == ids and saved["distances"] == scores, (where, "answer"))
    require(len(set(ids)) == len(ids) == len(scores) == 4 and min(ids) >= 0 and max(ids) < n
            and all(type(j) is int for j in saved["ranking"])
            and all(type(v) is float for v in saved["distances"])
            and list(zip(scores,ids)) == sorted(zip(scores,ids)), (where, "ranking"))
    require(all(type(saved[k]) is int and saved[k] >= 0 and
                (k == "ns" or saved[k] == value) for k,value in work.items())
            and saved["reads"] >= 4 and (saved["ns"] == 0) == (arm == "Cut"), (where, "work"))


def best(trace):
    # Repeated stock calls to a single ID still cost one each. Return it once.
    return sorted({(d,j) for _,_,j,d in trace})[:4]


def stock_cut(full, cut, trace, b):
    ids, scores, stats = cut
    clipped = int(full[2]["reads"] > b)
    require(stats == dict(reads=min(full[2]["reads"],b), ns=0, clipped=clipped)
            and len(trace) == stats["reads"] and all(l == -1 for l,_,_,_ in trace),
            "native cutoff accounting")
    if clipped:
        require(list(zip(scores,ids)) == best(trace), "first-B result")
    else:
        require(cut[:2] == full[:2], "changed unclipped result")
    return clipped


def bounded(answer, trace, b, level):
    ids, scores, t = answer
    levels = [l for l,_,_,_ in trace]
    counts = Counter(levels)
    require(b == t["budget"] == t["bound"] and t["level"] == level
            and t["reads"] == len(trace) == t["upper"]+t["base"] <= b
            and levels == sorted(levels, reverse=True) and 0 <= min(levels) <= max(levels) <= level
            and t["base"] == counts[0] and all(counts[l] <= 64 for l in counts if l)
            and t["upper_stops"] <= level and t["base_stops"] <= 1
            and (not t["base_stops"] or t["reads"] == b), "level budget")
    require(t["base"] == t["visit_writes"] == t["visit_resets"] <= t["visit_reads"]
            <= 1+t["edge_reads"] and t["edge_reads"] <= 32*t["expansions"] <= 32*t["reads"]
            and t["queue_checks"] <= 64*t["base"]+32 and t["queue_writes"] <= 33*t["base"],
            "bounded work")
    require(not any(t[k] for k in ("repair","repair_stops","cache_reads","offers","accepted",
                "evicted","chain_edges","entry_updates","edge_writes","bytes_written")),
            "query changed graph")
    base = trace[t["upper"]:]
    require(len({j for _,_,j,_ in base}) == t["base"] and list(zip(scores,ids)) == best(base),
            "bounded base selection")


def rescore(x,q,answers,traces):
    """Pay for each distinct candidate once here, check every occurrence."""
    ids = [j for ranking,_,_ in answers for j in ranking]
    saved = [d for _,scores,_ in answers for d in scores]
    error = float(np.max(np.abs(1. - dot(x[ids],q) - saved)))
    for trace in traces:
        for _,left,j,d in trace:
            require(left == -1 and 0 <= j < len(x), "invisible query candidate")
            ids.append(j)
            saved.append(d)
    unique, where = np.unique(ids,return_inverse=True)
    # Reconstruct the AVX kernel's eight float32 lanes and final reduction
    # independently of the index. No exhaustive scan or new ranking.
    require(np.array_equal(distances(x[unique],q)[where],saved) and error <= 2.e-6,
            "candidate distance")
    return error, len(unique)


def snapshot(out, directory, meta, x, cues, rows, reference, native):
    n = len(x)
    path = directory/f"snapshot_{n}.bin"
    require(meta["bytes"] == path.stat().st_size and meta["sha256"] == digest(path),
            (n, "snapshot digest"))
    b = budget(n)
    traced = rescored = clipped = 0
    error = 0.
    with closing(Index(out,n,path=path,stock=native)) as tree:
        info = tree.stats
        level = info["level"]
        require(tree.n == n and info["size_bytes"] == meta["bytes"] and level == meta["level"]
                and (native or level <= height(n)), (n, "snapshot metadata"))
        audit = tree.audit(x)
        require(audit["n"] == n and audit["level"] == level and audit["edges"] == info["edges"]
                and audit["max_base_degree"] <= 32 and audit["max_upper_degree"] <= 16
                and audit["chain_edges"] == (0 if native else 2*(n-1))
                and audit["checked"] == (0 if native else info["edges"])
                and (native or audit["reachable"] == n), (n, "links or cached scores"))
        for i,r in enumerate(rows):
            answers, traces = [], []
            if native:
                old = next(reference,None)
                require(old and (old["n"],old["i"]) == (n,i), "F631 request order")
                full, cut = tree.stock_probe(cues[i], trace=True)
                match(old["H32"],full,n,i,"F631")
                match(r["H32"],full,n,i,"H32")
                match(r["Cut"],cut,n,i,"Cut")
                clipped += stock_cut(full,cut,tree.trace,b)
                answers.extend((full,cut))
                traces.append(tree.trace)
            answer = tree.query(cues[i],trace=True)
            arm = "Same" if native else "Bound"
            match(r[arm],answer,n,i,arm)
            bounded(answer,tree.trace,b,level)
            answers.append(answer)
            traces.append(tree.trace)
            err,count = rescore(x,cues[i],answers,traces)
            error = max(error,err)
            traced += sum(map(len,traces))
            rescored += count
    return dict(sha256=meta["sha256"], bytes=meta["bytes"], setup_ns=info["setup_ns"],
                audit=audit, clipped=clipped, trace_scores=traced, rescored=rescored, max_error=error)


def replay(out,stock,x,cues,rows):
    """Run after live construction. Read one graph at a time, in arrival order."""
    start = perf_counter()
    report = out/"replay.json"
    require(not report.exists(), "fresh replay required")
    require(all(a.dtype == np.float32 and a.flags.c_contiguous and a.shape == (m,D)
                for a,m in ((x,SIZES[-1]),(cues,available(SIZES[-1])))), "replay arrays")
    files = {"snapshots.json":digest(out/"snapshots.json")}
    original = {name:digest(stock/name) for name in ("snapshots.json","results.jsonl","replay.json")}
    old = load(stock/"replay.json")
    require(old["queries"] == len(rows) == sum(map(available,SIZES)) and
            old["checks"] == 4*len(rows) and all(old["files"][k] == original[k] for k in
            ("snapshots.json","results.jsonl")), "F631 archive drift")
    reference = log(stock/"results.jsonl")
    prior, current = (load(root/"snapshots.json") for root in (stock,out))
    snapshots = []
    first = 0
    for n,p,q in zip(SIZES,prior,current,strict=True):
        group = rows[first:first+available(n)]
        require(p["n"] == n == q["n"] and all((r["n"],r["i"]) == (n,i)
                for i,r in enumerate(group)), (n, "prefix order"))
        native = snapshot(out,stock,p,x[:n],cues,group,reference,True)
        limited = snapshot(out,out,q,x[:n],cues,group,None,False)
        snapshots.append(dict(n=n, queries=len(group), native=native, bounded=limited))
        first += len(group)
        print("replayed",n,len(group),"clipped",native["clipped"],flush=True)
    require(first == len(rows) and next(reference,None) is None, "extra requests")
    both = [s[k] for s in snapshots for k in ("native","bounded")]
    result = dict(queries=first, checks=4*first, files=files, stock_files=original,
                  snapshots=snapshots, clipped=sum(s["clipped"] for s in both),
                  trace_scores=sum(s["trace_scores"] for s in both),
                  rescored=sum(s["rescored"] for s in both),
                  edge_scores=sum(s["audit"]["checked"] for s in both),
                  max_error=max(s["max_error"] for s in both), seconds=perf_counter()-start)
    save(report,result)
    return result
