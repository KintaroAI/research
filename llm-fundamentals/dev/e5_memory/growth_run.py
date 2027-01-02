"""F624. Measure live bounded search and flat ranking on identical growing prefixes."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from .audit import require, save
from .growth import ARMS, Forest, SIZES, exact, work
from .growth_gate import inputs


def measured(fn,*args):
    start = perf_counter_ns()
    result = fn(*args)
    result["ms"] = (perf_counter_ns()-start)/1e6
    return result


def charge(tree,stats,n):
    expected = work(n,tree.mode=="Near")
    latency, merges, comparisons = stats[:n].T
    sizes = [t.byte_counts() for t in tree.levels]
    require([t.n for t in tree.levels]==expected["levels"] and
            list(map(len,tree.roots()))==expected["roots"] and
            merges.sum()==expected["merges"]<n and
            comparisons.sum()==expected["comparisons"] and
            max(merges)<n.bit_length() and max(comparisons)<=31*(n.bit_length()-1) and
            expected["reads"]<=95*n.bit_length(), "work envelope")
    return dict(update_p50_us=float(np.median(latency)/1000),
                update_p95_us=float(np.percentile(latency,95)/1000),
                update_max_us=float(latency.max()/1000),
                update_total_s=float(latency.sum()/1e9),
                max_merges=int(merges.max()),max_comparisons=int(comparisons.max()),
                merges=int(merges.sum()),comparisons=int(comparisons.sum()),
                total_vectors=n+int(merges.sum()),bytes=sum(s[0] for s in sizes),
                allocated_bytes=sum(s[1] for s in sizes),
                levels=expected["levels"],roots=expected["roots"],reads=expected["reads"])


def run(out):
    data,cues,panel = inputs(out)
    # Hold both retrieval methods in RAM. The growing index sees only data[i]
    # at insertion and a cue at lookup. No support metadata in either call.
    data,cues = data.copy(),cues.copy()
    trees = {a:Forest(a) for a in ARMS}
    stats = {a:np.zeros((len(data),3),np.int64) for a in ARMS}
    saved = {a:[] for a in ARMS}
    begin = 0
    costs = []
    names = ("Flat",*ARMS)
    with (out/"results.jsonl").open("x") as stream:
        for n in SIZES:
            for i in range(begin,n):
                for a in ARMS[::1 if i%2==0 else -1]:
                    start = perf_counter_ns()
                    joins,comparisons = trees[a].insert(data[i])
                    stats[a][i] = perf_counter_ns()-start,joins,comparisons
            bill = {a:charge(t,stats[a],n) for a,t in trees.items()}
            require(bill["Time"]["reads"]==bill["Near"]["reads"],"unmatched lookup")
            costs.append(dict(n=n,**bill))
            print("inserted",n,"windows. reads",bill["Time"]["reads"],"by arm",flush=True)
            # Checks use an untimed separate call and do not change data or roots.
            for a,t in trees.items():
                before = t.seals()
                roots = t.roots()
                q = cues[0]
                ref = t.query(q,exhaustive=True)
                require(ref["ranking"]==exact(data[:n],q)["ranking"] and
                        ref["reads"]==bill[a]["total_vectors"], "full opening at scale")
                saved[a].append((before,roots,t.query(q)))
            for i,q in enumerate(cues):
                if panel[i]["group"]=="newer" and n<SIZES[-1]:
                    continue
                row = dict(n=n,i=i)
                offset = (i+len(costs))%3
                for a in names[offset:]+names[:offset]:
                    row[a] = measured(exact,data[:n],q) if a=="Flat" else measured(trees[a].query,q)
                    require(row[a]["reads"]==(n if a=="Flat" else bill[a]["reads"]),"query work")
                print(json.dumps(row,separators=(",",":"),allow_nan=False),file=stream)
            stream.flush()
            begin = n
            print("prefix finished",n,flush=True)
    for a,t in trees.items():
        for seals,roots,old in saved[a]:
            t.verify(seals)
            require(t.query(cues[0],roots)==old, ("historical replay",a))
        t.export(out)
        np.save(out/(a+"_inserts.npy"),stats[a])
    save(out/"cost.json",costs)
    print("all historical roots and node hashes passed",flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
