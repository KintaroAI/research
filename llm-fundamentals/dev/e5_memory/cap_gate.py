"""F639. Verify the bounded kernels, original task and displaced references."""
from pathlib import Path
import sys

from .audit import require, load, log
from .campaign import Setup, verify
from .cap_index import Index, budget
from .graph_gate import (SIZES, GROUPS, SOURCE, trusted, inputs, reference,
                         examples, disjoint, check_answer)
from .growth import exact
from .model import digest


PINS = {
    "replay.json":"909b98bb186aae6c8b6557a1bb0dee379320df31f3f86d0b01f5fe7abb0a9463",
    "build.json":"d255c2c5ad2d7f0b70b37e6ea4233042a61fdb8cc8041520fdf58474c9b636f0",
    "summary.json":"33a793ea8733b2db57e8d846b692731204ce1f0276d54f3446d04d7d92aa6836",
    "audit.json":"4f9ea696fbd2fb278981233d0adb8578ccafaf0aa8339354f678adb9f7d33c3b",
}


def pinned(stock,archive):
    for f,h in PINS.items():
        require(digest(stock/f)==h,("F631 source",f))
    trusted(stock,archive)
    for f,h in load(stock/"replay.json")["files"].items():
        require(digest(stock/f)==h,("stock replay",f))
    snaps = load(stock/"snapshots.json")
    require([s["n"] for s in snaps]==list(SIZES),"all prefixes")
    return snaps


def open_stock(out,stock,meta):
    p = stock/f"snapshot_{meta['n']}.bin"
    require(digest(p)==meta["sha256"],"changed H32 snapshot")
    return Index(out,SIZES[-1],path=p,stock=True)


def probes(out,stock,gate):
    build = load(out/"cap_build.json")
    tests = load(out/"cap_probe.json")
    require(build["archive_sha256"]==SOURCE and
            digest(out/"cap.so")==build["sha256"]==tests["sha256"] and
            digest(stock/"graph.so")==tests["stock_sha256"],"native source")
    for key,h in build["sources"].items():
        require(digest(Path(__file__).with_name(key))==h,key)
    require(build["reset_queries"]>65536 and build["repair_calls"] and
            tests["repair_stops"] and tests["snapshots"]==3 and
            tests["audit"]["checked"]==tests["audit"]["edges"]>0 and
            tests["native"]>=80 and tests["stock_boundary"]>=3,"synthetic metrics")
    for k in ("insertions","queries"):
        gate.passed("probe",k,build[k])
    for k,v in (("continued",tests["continued"]),("cuts",tests["cut_checks"]),
                ("reachable",tests["audit"]["reachable"]),("evicted",tests["evicted"])):
        gate.passed("probe",k,v)


def check(prior,stock,out,spec,archive):
    gate = Setup(out,spec)
    snaps = pinned(stock,archive)
    probes(out,stock,gate)
    for m in snaps:
        n = m["n"]
        require(digest(stock/f"snapshot_{n}.bin")==m["sha256"],"stock snapshot")
    x,cues,panel = inputs(prior)
    refs = reference(prior)
    first = examples(panel)
    for k,v in (("entries",len(x)),("cues",len(cues)),("queries",len(refs)),("snapshots",len(snaps))):
        gate.passed("workload",k,v)
    for name,count in GROUPS.items():
        gate.passed("coverage",name,count)
    answers = {(r["n"],r["i"]):r["H32"] for r in log(stock/"results.jsonl")}
    require(list(answers)==list(refs),"order drift")
    exact_hits = {i for i,r in enumerate(panel) if r["group"]=="old" and
                  r["support"][0] in refs[SIZES[-1],i]["Flat"]["ranking"]}
    kept = sum(panel[i]["support"][0] in answers[SIZES[-1],i]["ranking"] for i in exact_hits)
    require(len(exact_hits)==580 and kept==561,"reference outcomes")
    gate.passed("reference","flat",len(exact_hits))
    gate.passed("reference","h32",kept)
    other = disjoint(panel,first)
    capped = Index(out,len(x))
    base = open_stock(out,stock,snaps[0])
    initial = {k:[0,0] for k in ("Flat","H32","Same","Bound")}
    n = SIZES[0]
    for i,row in enumerate(x[:n]):
        capped.add(i,row)
    audit = capped.audit(x[:n])
    errors = []
    for target,i in first.items():
        q = cues[i]
        flat = exact(x[:n],q)["ranking"]
        require(flat==refs[n,i]["Flat"]["ranking"],"gold ranking")
        full,_ = base.stock_probe(q)
        require(full[0]==answers[n,i]["ranking"] and full[2]["reads"]==answers[n,i]["reads"],
                "stock answer or cost")
        hits = {"Flat":flat}
        for name,(ids,dist,stats) in (("H32",full),("Same",base.query(q)),("Bound",capped.query(q))):
            errors.append(check_answer(x[:n],q,(ids,dist,stats["reads"],stats["ns"])))
            require(name=="H32" or stats["reads"]<=budget(n),"overrun")
            hits[name] = ids
        for name,ids in hits.items():
            initial[name][0] += int(target in ids)
            initial[name][1] += int(other[target] in ids)
    base.close()
    capped.close()
    print("original, displaced",initial,flush=True)
    for k,(yes,no) in initial.items():
        require(yes>=.8*len(first) and no<=.05*len(first),(k,yes,no))
        gate.passed("cues",k,len(first))
    gate.finish(["cap.so","cap_build.json","cap_probe.json"],initial=initial,
                max_error=max(errors),probe_graph=audit,stock=PINS)


if __name__=="__main__":
    args = tuple(map(Path,sys.argv[2:]))
    if sys.argv[1]=="check":
        check(*args)
    else:
        require(sys.argv[1]=="verify","mode")
        verify(*args[2:4])
        pinned(args[1],args[-1])
