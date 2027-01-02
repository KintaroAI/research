"""F652. Freeze causal walks before looking at target access and discovery paths."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .audit import require,save,load
from .cap_index import Index
from .cap_replay import match,rescore
from .cap_run import fields
from .deferred import POLICIES,query,top4
from .deferred_gate import verify
from .deferred_verify import verify as verify_walk
from .dual_placement import N,QUERIES,orders
from .edge_geometry import _adjacency
from .graph_gate import inputs,reference
from .model import digest
from .pending_gate import roots
from .pending_paths import _incoming
from .pending_run import Trace,manifest


class Calls(Trace):
    def __init__(self):
        super().__init__()
        self.events = np.empty((len(self.ids),9),np.int32)


def boundary(result):
    """After each complete expansion both immediate policies saw the same set."""
    answer,trace,events,x = result
    parents = events[:,0]
    action = np.flatnonzero(events[:,3]>=0)
    action = action[np.argsort(events[action,3])]
    pops = [(trace[j][2],int(events[j,4])) for j in action]
    stop = answer[2]["base_stops"]
    end = pops[-1][1] if stop else len(trace)
    start = answer[2]["upper"]
    discovery = {trace[j][2]:(trace[j][3],int(parents[j])) for j in range(start,end)}
    require(len(discovery)==end-start and len(pops)==x["base_expansions"],"base coverage")
    return pops,stop,end,discovery


def capture(out,folder,path,ref,cues):
    rows = []
    saved = {a:Calls() for a in POLICIES}
    old = load(ref/"records.json")
    with np.load(ref/"Pending.npz") as z:
        earlier = dict(z)
    with closing(Index(out,N,path=path)) as tree:
        stats = tree.stats
        for i,q in enumerate(cues):
            x = {}
            row = dict(i=i)
            turn = i%3
            for a in POLICIES[turn:]+POLICIES[:turn]:
                answer,trace,events,extra = x[a] = query(tree,q,a)
                saved[a].append(trace,events)
                row[a] = dict(answer=fields(answer),extra=extra)
            original = x["Pending"]
            match(old[i]["Pending"]["answer"],original[0],N,i,"Pending")
            span = slice(*earlier["offsets"][i:i+2])
            levels,_,ids,dist = zip(*original[1],strict=True)
            require(np.array_equal(earlier["events"][span],original[2][:,:8])
                    and np.array_equal(earlier["distances"][span],dist)
                    and np.array_equal(earlier["levels"][span],levels)
                    and np.array_equal(earlier["ids"][span],ids),"changed F649 search")
            entry = original[0][2]["upper"]+1
            require(all(z[0][2]["upper"]==entry-1 and z[1][:entry]==original[1][:entry]
                        for z in x.values()),"upper route or entry changed")
            require(boundary(original)==boundary(x["Last"]),("complete expansion mismatch",i))
            n = min(len(v[1]) for v in x.values())
            row["matched"] = dict(reads=n,**{a:top4(x[a][1],n)[0] for a in POLICIES})
            suffix = x["Deferred"]
            row["semantic"] = top4(suffix[1],suffix[3]["semantic_prefix_reads"])[0]
            rows.append(row)
        require(stats==tree.stats,"graph modified")
    save(folder/"records.json",rows)
    for a in POLICIES:
        saved[a].save(folder/(a+".npz"))
    return dict(stats=stats,queries=len(rows))


def history(t,records,adj,targets):
    """Chain usage on a discovery path does not prove the chain is necessary."""
    incoming = _incoming(adj,targets.values())
    examples = {}
    totals = Counter()
    for i,target in targets.items():
        start,end = t["offsets"][i:i+2]
        answer = records[i]["answer"]
        base = slice(start+answer["upper"],end)
        ids = t["ids"][base].tolist()
        events = t["events"][base].tolist()
        positions = {j:k for k,j in enumerate(ids)}
        hit = target in answer["ranking"]
        trail,links = [],[]
        if target in positions:
            v = target
            while v!=-1:
                trail.append(v)
                j = positions[v]
                parent = events[j][0]
                if parent!=-1:
                    require(positions[parent]<j,"cycle in discovery path")
                    links.append("chain" if abs(v-parent)==1 else "semantic")
                v = parent
            category = "hit" if hit else "outside"
            if hit:
                totals["hops"] += len(links)
                totals["any_chain"] += int("chain" in links)
                totals["earlier_chain"] += int("chain" in links[1:])
                totals["final_chain"] += int(links[:1]==["chain"])
        else:
            before = incoming[target]
            seen = [v for v in before if v in positions]
            expanded = [v for v in seen if events[positions[v]][3]>=0]
            if expanded:
                require(len(expanded)==1 and answer["base_stops"] and
                        events[positions[expanded[0]]][3]+1==records[i]["extra"]["base_expansions"],
                        "completed predecessor skipped target")
                category = "interrupted"
            elif seen:
                category = "not_expanded"
            else:
                category = "unseen" if before else "no_incoming"
        totals[category] += 1
        examples[str(i)] = dict(category=category,trail=trail[::-1],links=links[::-1])
    return dict(totals=dict(totals),examples=examples)


def validate(folder,path,x,cues,targets):
    adj = _adjacency(path)
    rows = load(folder/"records.json")
    require([r["i"] for r in rows]==list(range(QUERIES)),"request order")
    metrics = {}
    for a in POLICIES:
        records = [r[a] for r in rows]
        file = folder/(a+".npz")
        with np.load(file,allow_pickle=False) as z:
            t = dict(z)
        bill = verify_walk(t,records,adj,policy=a)
        maximum = 0.
        distinct = 0
        for i,r in enumerate(records):
            p = r["answer"]
            s = slice(*t["offsets"][i:i+2])
            trace = [(l,-1,j,d) for l,j,d in zip(t["levels"][s].tolist(),t["ids"][s].tolist(),
                                                t["distances"][s].tolist(),strict=True)]
            err,count = rescore(x,cues[i],[(p["ranking"],p["distances"],p)],[trace])
            maximum = max(maximum,err)
            distinct += count
        metrics[a] = dict(**bill,history=history(t,records,adj,targets),max_error=maximum,
                          distinct=distinct,unpacked_bytes=sum(v.nbytes for v in t.values()),
                          packed_bytes=file.stat().st_size)
    return metrics


def worker(mode,g,k,prior,pending,out,src):
    start = perf_counter()
    folder = out/g/k
    path = src/f"snapshot_{N}.bin"
    pin = load(out/"qualification.json")["replay"][g][k]["sha256"]
    require(digest(path)==pin,"snapshot drift")
    x,cues,panel = inputs(prior)
    files = ["records.json",*(a+".npz" for a in POLICIES)]
    if mode=="live":
        folder.mkdir(parents=True)
        result = capture(out,folder,path,pending/g/k,cues)
    else:
        order = orders()[k]
        inv = np.argsort(order)
        refs = reference(prior)
        targets = {i:int(inv[r["support"][0]]) for i,r in enumerate(panel) if r["group"]=="old"
                   and r["support"][0] in refs[N,i]["Flat"]["ranking"]}
        require(len(targets)==580,"eligibility")
        result = validate(folder,path,x[order],cues,targets)
    require(digest(path)==pin,"graph changed")
    seconds = perf_counter()-start
    print(mode,g,k,round(seconds,2),flush=True)
    paths = {str((folder/f).relative_to(out)):digest(folder/f) for f in files}
    return dict(result=result,seconds=seconds,files=paths,snapshot=pin)


def run(mode,prior,stock,cap,dual,place,edge,pending,out,spec,archive):
    verify(prior,stock,cap,dual,place,edge,pending,out,spec,archive)
    target = out/(mode+".json")
    require(mode in ("live","replay") and not target.exists(),"new run expected")
    if mode=="replay":
        manifest(out,"live")
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn"),
                             max_tasks_per_child=1) as pool:
        jobs = {(g,k):pool.submit(worker,mode,g,k,prior,pending,out,src)
                for (g,k),src in roots(cap,place,edge).items()}
        records = {g+"/"+k:j.result() for (g,k),j in jobs.items()}
    files = {f:h for r in records.values() for f,h in r["files"].items()}
    if mode=="replay":
        require(files==manifest(out,"live")["files"],"changed listings")
        files["live.json"] = digest(out/"live.json")
    save(target,dict(mode=mode,files=files,records=records,seconds=perf_counter()-start))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
