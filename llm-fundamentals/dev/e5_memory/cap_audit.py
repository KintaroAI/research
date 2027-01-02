"""F639. Rejoin archived and capped routes, recount source recovery and charge all requests."""
import json
from pathlib import Path
import sys

import numpy as np

from .campaign import verify
from .cap_cost import check_cost, FIELDS
from .graph_audit import BASE, PINNED, digest, load, read_log, distances, work
from .growth_audit import GROUPS, SCALES, addresses, inputs


NEW = ("H32","Cut","Same","Bound")
ARMS = BASE+NEW
N = SCALES[-1]
SOURCE = "cb6d037eedebb34a7134e7dc78966441dfd04c9cf5ee93911be911ced951c44c"
STOCK = "4f9ea696fbd2fb278981233d0adb8578ccafaf0aa8339354f678adb9f7d33c3b"


def check(ok, where):
    if not ok:
        raise ValueError(f"F639 audit mismatch at {where}")


def resample(articles, hits, saved):
    """Cluster the original 638 questions before masking on exact retrieval."""
    labels = sorted(set(articles))
    check(len(labels)==43, "old article count")
    by = [labels.index(a) for a in articles]
    draws = np.random.default_rng(639).multinomial(43,[1/43]*43,size=20000)
    def counts(mask):
        return np.bincount(by,weights=mask,minlength=43)
    exact = hits["Flat"]
    eligible = counts(exact)
    all_rows = counts(np.ones_like(exact))
    kept = {a:counts(exact & h) for a,h in hits.items()}
    results = {}
    for arm, won in hits.items():
        changes = dict(retention=kept[arm], vs_flat=counts(won)-eligible)
        for ref in ("Time","Near","H32","Same","Cut","Bound"):
            changes["vs_"+ref.lower()] = kept[arm]-kept[ref]
        results[arm] = {}
        for name, shift in changes.items():
            base = all_rows if name=="vs_flat" else eligible
            n = draws @ base
            check(n.min()>0, (arm,name,"empty draw"))
            sample = (draws @ shift)/n
            ci = np.percentile(sample,[2.5,97.5])
            point = float(shift.sum()/base.sum())
            actual = saved[arm][name]
            check(actual["articles"]==43 and actual["point"]==point and
                  np.allclose(ci,actual["ci95"],atol=1.e-12,rtol=0), (arm,name,"interval"))
            results[arm][name] = dict(point=point,ci95=ci.tolist(),articles=43)
        new = hits["Bound"] & exact
        results[arm]["bound_vs_arm"] = dict(gained=int((new & ~won).sum()),
                                             lost=int((exact & won & ~new).sum()))
    return results


def score(panel, indices, rows, methods, saved):
    label = panel[indices[0]]["group"]
    check(saved["queries"]==len(indices)==GROUPS[label], (label,"count"))
    truth = np.array([panel[i]["support"] for i in indices])
    order = {a:np.array([rows[i][a]["ranking"] for i in indices]) for a in methods}
    exact = order["Flat"]
    any_hits, all_hits = {},{}
    for arm, ids in order.items():
        match = (truth[:,:,None] == ids[:,None,:]).any(2)
        any_hits[arm], all_hits[arm] = match.any(1), match.all(1)
    base = all_hits["Flat"]
    report = dict(queries=len(indices))
    for arm, ids in order.items():
        won = all_hits[arm]
        common = (ids[:,:,None]==exact[:,None,:]).any(2)
        item = dict(all=int(won.sum()), any=int(any_hits[arm].sum()), kept=int((base & won).sum()),
                    lost=int((base & ~won).sum()), gained=int((~base & won).sum()),
                    overlap=int(common.sum()), same_set=int(common.all(1).sum()),
                    same_order=int((ids==exact).all(1).sum()), same_first=int((ids[:,0]==exact[:,0]).sum()),
                    distinct=int(np.unique(truth[won]).size))
        if "Native" in order:
            item["native_overlap"] = int((ids[:,:,None]==order["Native"][:,None,:]).any(2).sum())
            item["native_kept"] = int((won & all_hits["Native"]).sum())
        for k,v in item.items():
            check(saved[arm][k] == v, (label,arm,k,v))
        if "comparisons" in saved[arm]:
            item["comparisons"] = work([rows[i][arm]["reads"] for i in indices],
                                       saved[arm]["comparisons"], (label,arm))
        report[arm] = item
    if label=="old":
        intervals = resample([panel[i]["article"] for i in indices], all_hits, saved)
        for arm in methods:
            report[arm].update(intervals[arm])
    return report


def initial(panel, rows, saved):
    first = {}
    for i,p in enumerate(panel):
        if p["group"] == "old":
            first.setdefault(p["support"][0],i)
    ids = sorted(first, key=lambda j:(panel[first[j]]["article"], first[j]))
    wrong = ids[96:]+ids[:96]
    check(len(ids)==192 and all(panel[first[t]]["article"] != panel[first[u]]["article"]
                                for t,u in zip(ids,wrong)), "disjoint displacement")
    results = {}
    for arm in ("Flat","H32","Same","Bound"):
        returned = [rows[first[t]][arm]["ranking"] for t in ids]
        good = sum(t in s for t,s in zip(ids,returned))
        bad = sum(u in s for u,s in zip(wrong,returned))
        check([good,bad]==saved[arm] and good >= .8*192 and bad <= .05*192, (arm,"qualification"))
        results[arm] = [good,bad]
    return results


def join(n, raw, reference, stock, native, stream, cues):
    """Verify full H32 parity, cut completion, visibility and every returned AVX score."""
    budget = 352+94*SCALES.index(n)
    rows = []
    for i,row in enumerate(raw):
        key = n,i
        check((row["n"],row["i"]) == key, (key,"request order"))
        merged = dict(row)
        merged.update({k:reference[key][k] for k in BASE})
        if n==N:
            merged["Native"] = native[key]
            check(merged["Native"]["reads"]==n and
                  set(merged["Native"]["ranking"]) == set(merged["Flat"]["ranking"]),
                  (key,"native endpoint"))
        for arm in ("Time","Near"):
            check(merged[arm]["reads"] == budget,(key,arm,"tree cost"))
        h,cut = row["H32"],row["Cut"]
        check(all(h[k]==stock[key]["H32"][k] for k in ("ranking","distances","reads")),
              (key,"stock trajectory"))
        clipped = h["reads"]>budget
        check(cut["reads"]==min(budget,h["reads"]) and cut["clipped"]==int(clipped)
              and (clipped or all(cut[k]==h[k] for k in ("ranking","distances"))),
              (key,"stock truncation"))
        ids, values = [], []
        for arm in NEW+(("Native",) if n==N else ()):
            result = merged[arm]
            ranking, scores = result["ranking"], result["distances"]
            check(addresses(ranking,n,4) and len(scores)==4 and
                  list(zip(scores,ranking))==sorted(zip(scores,ranking)), (key,arm,"order or IDs"))
            check(type(result["reads"]) is int and result["reads"] >= 4 and
                  (arm not in ("Bound","Same","Cut") or result["reads"]<=budget) and
                  (result["ns"]==0 if arm=="Cut" else result["ns"]>0), (key,arm,"work"))
            ids.extend(ranking)
            values.extend(scores)
        check(np.array_equal(distances(stream[ids],cues[i]),values), (key,"AVX verification"))
        rows.append(merged)
    return rows


def cost(n, rows, methods, inserts, stock_writes, paid, saved):
    def timed(key,reads,elapsed):
        item = work(reads,saved[key],(n,key))
        item["ns"] = work(elapsed,saved[key]["ns"],(n,key,"time"))
        return item
    start = n//2 if n>1024 else 0
    bill = {"writes":timed("writes",*inserts[:n].T),
            "increment":timed("increment",*inserts[start:n].T)}
    stock_total = int(stock_writes[:n,0].sum())
    build = dict(Flat=0, Time=0, Near=31*(n-156-30*SCALES.index(n)),
                 H32=stock_total, Cut=stock_total, Same=stock_total, Bound=bill["writes"]["total"])
    check(all(saved["build"][k] == v for k,v in build.items()), (n,"maintenance costs"))
    bill["build"] = build
    for arm in methods:
        calls = [r[arm]["reads"] for r in rows]
        times = [round(r[arm]["ms"]*1.e6) if arm in BASE else r[arm]["ns"] for r in rows]
        bill[arm] = timed(arm,calls,times)
        if arm == "Native":
            continue
        paid[arm] += sum(calls)
        total = paid[arm]+build[arm]
        check(saved[arm]["cumulative_queries"]==paid[arm] and saved[arm]["cumulative_total"]==total,
              (n,arm,"all previous reads plus construction"))
        bill[arm].update(cumulative_queries=paid[arm],cumulative_total=total)
    return bill


def links(prior, stock, out, archive, summary, replay, pins):
    check(digest(archive)==SOURCE, "hnswlib source")
    check(all(digest(prior/f)==h for f,h in PINNED.items()), "F624 reference")
    check(pins["audit.json"]==STOCK and all(digest(stock/f)==h for f,h in pins.items()),
          "F631 admission hashes")
    proof = load(stock/"audit.json")
    check(proof["queries"]==6296 and proof["endpoint_queries"]==934 and proof["reference"]==PINNED,
          "F631 coverage")
    for name,h in proof["sha256"].items():
        check(digest(stock/name)==h, (name,"F631 archive"))
    files = ("results.jsonl","inserts.npy","snapshots.json","replay.json","cap_build.json",
             "cap_probe.json","qualification.json")
    hashes = {f:digest(out/f) for f in files}
    check(all(summary["files"][f]==h for f,h in hashes.items()), "changed scored files")
    build = load(out/"cap_build.json")
    check(build["archive_sha256"]==SOURCE and build["sha256"]==digest(out/"cap.so"), "kernel")
    check((replay["queries"],replay["checks"])==(6296,25184) and
          "snapshots.json" in replay["files"] and
          set(replay["stock_files"])=={"results.jsonl","snapshots.json","replay.json"} and
          all(digest(out/f)==h for f,h in replay["files"].items()) and
          all(digest(stock/f)==h for f,h in replay["stock_files"].items()), "replayed inputs")
    hashes.update({"summary.json":digest(out/"summary.json"),"stock_audit":STOCK})
    return hashes


def replay_cost(replay, counts, rows, stats, out, stock):
    # Independent replay is charged separately. The clipped prefix trace is
    # nested inside H32, so the two trace passes consist of Cut+Same and Bound.
    check(len(replay["snapshots"])==len(SCALES), "historical versions")
    records = zip(replay["snapshots"], SCALES, load(stock/"snapshots.json"),
                  load(out/"snapshots.json"), strict=True)
    for rec,n,old,meta in records:
        current = [r for r in rows if r["n"]==n]
        check((rec["n"],rec["queries"])==(n,len(current)), "replay coverage")
        for root, label, arms, saved in ((out,"bounded",("Bound",),meta),
                                         (stock,"native",("Cut","Same"),old)):
            item = rec[label]
            snap = root/f"snapshot_{n}.bin"
            calls = sum(r[a]["reads"] for r in current for a in arms)
            check(n==saved["n"]==item["audit"]["n"] and item["audit"]["level"]==saved["level"]
                  and item["bytes"]==saved["bytes"]==snap.stat().st_size and
                  digest(snap)==item["sha256"]==saved["sha256"] and
                  item["trace_scores"]==calls and item["max_error"]<=2.e-6,
                  (n,label,"snapshot or trace amount"))
        check(rec["native"]["clipped"]==sum(r["Cut"]["clipped"] for r in current),
              (n,"clipped requests"))
        graph = rec["bounded"]["audit"]
        levels = stats[:n,FIELDS.index("level")]
        edges = int(stats[:n,FIELDS.index("edge_writes")].sum()-stats[:n,FIELDS.index("evicted")].sum())
        expected = 32+3076*n+4*(n+int(levels.sum()))+8*edges
        check(graph["reachable"]==n and graph["chain_edges"]==meta["chain_edges"]==2*(n-1)
              and graph["edges"]==graph["checked"]==meta["edges"]==edges
              and meta["level"]==levels.max() and meta["entry"]==levels.argmax()
              and meta["bytes"]==meta["size_bytes"]==expected, (n,"verified graph"))
        check(meta["capacity"]==N and meta["seed"]==624 and
              meta["allocated_bytes"]==counts["storage"]["allocated_at_n"] and
              meta["scratch_bytes"]==counts["storage"]["scratch_at_n"], (n,"allocation"))
    reported = replay["snapshots"][-1]["bounded"]
    check(reported["bytes"]==counts["storage"]["snapshot_bytes"] and
          reported["audit"]["edges"]==counts["storage"]["semantic_edges"], "stored edges")
    both = [s[k] for s in replay["snapshots"] for k in ("native","bounded")]
    check(all(replay[k]==sum(s[k] for s in both) for k in ("trace_scores","rescored","clipped"))
          and replay["edge_scores"]==sum(s["audit"]["checked"] for s in both)
          and replay["clipped"]==counts["cut"]["clipped"], "audit totals")


def decide(scales, counts, saved):
    end = scales[str(N)]
    old = end["old"]
    check([old[k]["kept"] for k in ("Flat","Time","Near","H32")]==[580,267,199,561],
          "known endpoint successes")
    cost_end = end["cost"]
    check(cost_end["Flat"]["cumulative_total"]==222038016 and
          cost_end["Bound"]["cumulative_total"]==counts["reads"], "lifetime totals")
    for name,label in zip(NEW,("native","cut","same","query"),strict=True):
        check(cost_end[name]["cumulative_queries"]==counts[label]["reads"], (name,"all queries"))
    # Independently sum each size class. For a boundary write use the new size.
    read_cap = sum((934 if n==N else 766)*(352+94*d) for d,n in enumerate(SCALES))
    write_cap = sum((min(N+1,2**(b+1))-2**b)*(352+94*max(0,b-10)+64*(b//4+1))
                    for b in range(N.bit_length()))
    check(read_cap==counts["query"]["bound"]==4342848 and
          write_cap==counts["insert"]["bound"]==145403794 and
          counts["reads"]<=counts["bound"]==write_cap+read_cap, "summed caps")
    retained = old["Bound"]["kept"]
    passed = retained>=522 and counts["reads"]<222038016
    check(saved["passed"] is passed, ("primary decision",passed))
    return dict(passed=passed, retained=retained, eligible=580, operations_verified=True,
                total=counts["reads"], flat_total=222038016, read_cap=read_cap, write_cap=write_cap)


def run(prior, stock, out, spec, archive):
    proof = verify(out,spec)
    summary, replay = load(out/"summary.json"), load(out/"replay.json")
    hashes = links(prior,stock,out,archive,summary,replay,proof["stock"])
    check(summary["scales"].keys()==set(map(str,SCALES)) and
          (summary["seed"],summary["draws"])==(639,20000), "score metadata")
    stream, cues, reference = inputs(prior)
    panel = load(prior/"panel.json")
    check(all((p["group"]=="newer")==(i>=766) for i,p in enumerate(panel)), "later target schedule")
    stock_rows = read_log(stock/"results.jsonl",set(reference))
    native = read_log(stock/"native.jsonl",{(N,i) for i in range(934)})
    logged = read_log(out/"results.jsonl",set(reference))
    check(list(logged)==list(reference)==list(stock_rows) and len(logged)==6296, "request alignment")
    stats = np.load(out/"inserts.npy",allow_pickle=False)
    writes = np.load(stock/"inserts.npy",allow_pickle=False)
    check(writes.shape==(N,2) and writes.dtype==np.int64, "stock insertion log")
    calls = check_cost(stats,list(logged.values()),N)
    check(summary["work"]==calls and summary["initial"]==proof["initial"], "work and admission")
    replay_cost(replay,calls,list(logged.values()),stats,out,stock)
    insert = stats[:,[FIELDS.index("reads"),FIELDS.index("ns")]]
    scales, paid = {}, dict.fromkeys(ARMS,0)
    for n in SCALES:
        saved = summary["scales"][str(n)]
        raw = [logged[n,i] for i in range(934 if n==N else 766)]
        rows = join(n,raw,reference,stock_rows,native,stream,cues)
        if n==1024:
            control = initial(panel,rows,proof["initial"])
        methods = ARMS+(("Native",) if n==N else ())
        charges = cost(n,rows,methods,insert,writes,paid,saved["cost"])
        scale = scales[str(n)] = dict(cost=charges)
        for label in GROUPS:
            indices = [i for i in range(len(rows)) if panel[i]["group"]==label]
            if label=="newer" and n!=N:
                check(not indices and label not in saved, (n,"unavailable later target"))
                continue
            scale[label] = score(panel,indices,rows,methods,saved[label])
        scale["overlap"] = {a:sum(scale[g][a]["overlap"] for g in GROUPS if g in scale)
                            for a in methods}
    decision = decide(scales,calls,summary)
    report = dict(queries=len(logged), files=hashes, initial=control, scales=scales,
                  work=calls, decision=decision, passed=decision["passed"], seed=639, draws=20000)
    (out/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("F639 audit of 6296 requests, 131072 writes and graph controls",decision)


if __name__=="__main__":
    if len(sys.argv)!=6:
        sys.exit("usage: python -B -m e5_memory.cap_audit PRIOR STOCK OUT SPEC ARCHIVE")
    run(*map(Path,sys.argv[1:]))
