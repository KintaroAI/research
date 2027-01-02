"""F657 LongMemEval. Freeze both trees before selecting a scorer at each cut.

The F625 search sees only the cue, the selected matrices and the original
visible history. Save complete scores after ranking for independent replay.
Window and group indices start at zero, session addresses at one. The fine
table follows the permutation, while trace.windows uses original window IDs.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
import torch

from memory_eval import longmemeval, public
from memory_eval.run import no_overlap
from .audit import load, log, require, save
from .budget_gate import SHORT
from .flat import cache, dot
from .model import digest
from .repair import builders, frozen, reference
from .routing import search
from .stage_articles import KEEP, PATHS, WIDTH, PINS as ARTICLES
from .trial_open import History, emit, evaluate
from .verify_route import READS, STAGES

SOURCE = "longmemeval/longmemeval_s_cleaned.json"
PINS = {k:ARTICLES[k] for k in ("audit.json","training.json","J.pt","S.pt")}
PINS.update({"open/public.jsonl":"dd2c284aef7a7797413749dbfe50330d7d09f62f823ca396c7901d7369e942a9",
             "open.json":"afca755a690472077a773b9648a21567cf6c3eff0bd82fe462e1e523367bf04b"})
TOTALS = dict(histories=500, eligible=470, missing=30, over_budget=14, single=170,
              multi=300, singletons=64, checks=1000)
EXPECTED = dict(J=(383,454,118959,7936), S=(372,450,118610,7867))
GROUPS = ("top_groups", "middle_groups", "bottom_groups")


def setup(sources, latent):
    torch.set_num_threads(1)
    require(all(digest(latent/f)==h for f,h in PINS.items()), "F625 source changed")
    require(digest(sources/SOURCE)==public.FILES[SOURCE], "LongMemEval source changed")
    folder = Path(os.environ["E5_CACHE"])
    info = load(folder/"meta.json")
    require(info["files"]==SHORT and (info["width"],info["overlap"])==(120,8),
            "E5 short windows")
    meta,base = load(latent/"training.json"),reference()
    require(all(meta[k]==base[k] for k in ("manifest","stream_sha256","steps","seed")),
            "F625 training stream")
    return cache(str(folder)), {k:frozen(latent,k,meta).encode for k in "JS"}


def histories(sources, latent):
    old = (r for r in log(latent/"open/public.jsonl") if r["dataset"]=="longmemeval")
    for i,(case,row) in enumerate(zip(longmemeval.load(sources/SOURCE),old,strict=True)):
        q, = case.queries
        require((row["case"],row["index"],row["scale"],q.at)==
                (case.id,1,"mixed",len(case.records)),("case identity",i))
        yield i,case,q,row


def state(case_id, h, cue):
    key = sha256(case_id.encode())
    for a in (h.order,h.owners,h.keys,*h.stacks["J"],*h.stacks["S"],cue):
        key.update(str((a.shape,a.dtype.str)).encode())
        key.update(np.ascontiguousarray(a))
    return key.hexdigest()


def work(answer, trace):
    return dict(reads=answer["reads"], candidates=answer["candidates"],
                **{k:trace[k] for k in READS})


def check_gate(proof, latent):
    require(all(proof[k]==v for k,v in TOTALS.items()) and proof["pins"]==PINS
            and proof["cache"]==SHORT and proof["source_sha256"]==public.FILES[SOURCE]
            and len(set(proof["states"]))==len(proof["states"])==500
            and sha256("".join(proof["states"]).encode()).hexdigest()==proof["states_sha256"],
            "F625 admission or input state")
    old = load(latent/"open.json")["primary"]["arms"]
    for arm,expected in EXPECTED.items():
        r = proof["arms"][arm]
        require(r["matched"]==500 and tuple(r[k] for k in ("all","any","reads","candidates"))==expected
                and all(v==old[arm][k] for k,v in r.items() if k!="matched"),
                (arm,"F625 replay count or cost"))


def gate(sources, latent, out):
    out.mkdir(parents=True, exist_ok=True)
    require(not (out/"open_gate.json").exists(), "existing open gate")
    bank,models = setup(sources,latent)
    # F625 traces reference best A and C leaves and check A/H top identity.
    merges = {**builders(original_only=True), **models}
    states, groups, counts = [], Counter(), Counter()
    totals = {a:Counter() for a in "JS"}
    for i,case,q,row in histories(sources,latent):
        h = History(bank,merges)
        h.advance(case.records,q.at,i)
        cue, = bank.get(q.text,True)
        states.append(state(case.id,h,cue))
        common,answers,traces = evaluate(h,q,case.records,i,False,True)
        require(common==row["common"],(case.id,"question"))
        groups[q.group] += 1
        n = len(q.support)
        counts.update(histories=1,eligible=int(n>0),missing=int(n==0),over_budget=int(n>4),
                      single=int(n==1),multi=int(n>1),singletons=int(len(h.order)%8==1))
        for a in "JS":
            def stable(d):
                return {k:v for k,v in d.items() if k not in ("retrieval_ms","query_ms")}
            current = dict(**answers[a],trace=traces[a])
            require(stable(current)==stable(row["arms"][a]),(case.id,a,"F625 response and trace"))
            counts["checks"] += 1
            scores = current["scores"]
            totals[a].update(matched=1,all=scores.get("all",0),any=scores.get("any",0),
                             **work(current,traces[a]))
    require(groups==public.GROUPS["longmemeval"], "LongMemEval groups")
    proof = dict(**counts,arms=totals,pins=PINS,cache=SHORT,source_sha256=public.FILES[SOURCE],
                 states=states,states_sha256=sha256("".join(states).encode()).hexdigest())
    check_gate(proof,latent)
    save(out/"open_gate.json",proof)
    print("F625 LongMemEval replays",dict(counts),flush=True)


class Trees(History):
    def check_layers(self):
        require(set(self.stacks)=={"J","S"}, "expected two independently built trees")


def scores(h,cue):
    """Offline tables. Entries for a case have lengths n and ceil(n / width)."""
    tables = dict(fine=dot(h.keys,cue)[h.order])
    for a in "JS":
        for w,v in zip(WIDTH,reversed(h.stacks[a]),strict=True):
            tables[a+str(w)] = dot(v,cue)
    require(all(x.dtype==np.float64 and np.isfinite(x).all() for x in tables.values()),
            "finite CPU tables")
    return tables


def replay(h, tables, arms):
    """Sort complete tables, then filter by parent IDs. Check active-only search."""
    n = len(h.order)
    owners = h.owners[h.order]
    best = np.full(len(h.pieces)+1,-np.inf)
    np.maximum.at(best,owners,tables["fine"])
    full = tables["fine"]==best[owners]
    decisions = {}
    for path,item in arms.items():
        active = np.ones(len(h.first[2]),bool)
        trace = dict(n_windows=n)
        for j,(a,w,k) in enumerate(zip(path,WIDTH,KEEP,strict=True)):
            values = tables[a+str(w)]
            ids = np.lexsort((h.first[2-j],-values))
            selected = ids[active[ids]][:k]
            trace[READS[j]] = int(active.sum())
            groups = trace[GROUPS[j]] = sorted(selected.tolist())
            require(groups==decisions.setdefault(path[:j+1],groups), (path,j,"earlier choices"))
            slots = (w*selected[:,None]+np.arange(w)).ravel()
            slots = slots[slots<n]
            trace[STAGES[j]] = np.unique(owners[slots]).tolist()
            trace["full_"+STAGES[j]] = np.unique(owners[slots[full[slots]]]).tolist()
            if w>2:
                mask = np.zeros(len(values),bool)
                mask[selected] = True
                active = mask.repeat(2)[:len(h.first[1-j])]
        trace["windows"] = sorted(h.order[slots].tolist())
        trace["leaf_reads"] = len(slots)
        local = np.full_like(best,-np.inf)
        np.maximum.at(local,owners[slots],tables["fine"][slots])
        ranking = sorted(trace["visited"],key=lambda p:(-local[p],p))[:4]
        require(item==dict(ranking=ranking,reads=sum(trace[k] for k in READS),
                           candidates=len(slots)),(path,"active search and full replay"))
        item["trace"] = trace


def walk(h,cue):
    """Select already-computed levels, indexed bottom up by the original search."""
    arms = {}
    for path in PATHS:
        stack = [h.stacks[a][d] for d,a in enumerate(reversed(path))]
        arms[path] = search(h.keys,h.order,h.owners,stack,h.first,cue,4,1)
    tables = scores(h,cue)
    replay(h,tables,arms)
    return arms,tables


def test(sources, latent, out):
    proof = load(out/"open_gate.json")
    check_gate(proof,latent)
    bank,models = setup(sources,latent)
    tables = defaultdict(list)
    totals = {a:Counter() for a in PATHS}
    storage = Counter()
    with (out/"open.jsonl").open("x") as stream:
        for i,case,q,row in histories(sources,latent):
            h = Trees(bank,models)
            h.advance(case.records,q.at,i)
            cue, = bank.get(q.text,True)
            require(state(case.id,h,cue)==proof["states"][i],(case.id,"changed tree or cue"))
            arms,local = walk(h,cue)
            common = dict(group=q.group,at=q.at,support=list(q.support),
                          over_budget=len(q.support)>4,zero_overlap=no_overlap(q,case.records))
            require(row["common"]==common,(case.id,"common"))
            for a in "JS":
                ref,now = row["arms"][a],arms[a*3]
                require(all(ref[k]==now[k] for k in ("ranking","reads","candidates")) and
                        all(ref["trace"][k]==v for k,v in now["trace"].items()
                            if k not in ("middle_groups","bottom_groups")),(case.id,a,"endpoint"))
            for a,r in arms.items():
                totals[a].update(work(r,r["trace"]))
            for key,x in local.items():
                tables[key].append(x)
            storage.update(windows=len(h.order),leaf_bytes=h.keys.nbytes,
                         index_bytes=sum(x.nbytes for x in (h.order,h.owners,*h.first)),
                         **{a+"_bytes":sum(x.nbytes for x in h.stacks[a]) for a in "JS"})
            emit(stream,dict(dataset="longmemeval",scale="mixed",case=case.id,index=1,
                             common=common,n_windows=len(h.order),order=h.order.tolist(),
                             counts=list(map(len,h.pieces)),arms=arms))
    require(len(tables["fine"])==500 and storage["J_bytes"]==storage["S_bytes"],
            "open coverage")
    arrays = {k:np.concatenate(v) for k,v in tables.items()}
    np.savez(out/"open_tables.npz",**arrays)
    storage["offline_scores"] = sum(len(x) for x in arrays.values())
    storage["offline_bytes"] = sum(x.nbytes for x in arrays.values())
    files = {k:digest(out/k) for k in ("open.jsonl","open_gate.json","open_tables.npz")}
    storage["archive_bytes"] = sum((out/k).stat().st_size for k in files)
    save(out/"open_meta.json",dict(files=files,conditions=PATHS,arms=totals,storage=storage,
                                    states_sha256=proof["states_sha256"]))
    print("Eight LongMemEval paths verified",dict(storage),flush=True)


if __name__=="__main__":
    {"gate":gate,"test":test}[sys.argv[1]](*map(Path,sys.argv[2:]))
