"""F610. Verify the panel, search, token positions, visit evidence and paired scores on CPU."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random

from tokenizers import Tokenizer

from memory_fetch import digest, FILES, REV
from reading_audit import lines
from reading_note_audit import encode, masked, writers
from pickup_check_panel import verify
from pickup_check_reads import audit_reads


def batch_cost(c, lengths, size, limit, suffix=None, generation=None):
    assert c["calls"]==len(lengths) and c["input"]==sum(lengths)
    if suffix is not None:
        assert c["targets"]==sum(suffix)
    padded = steps = 0
    order = sorted(range(len(lengths)), key=lambda j:lengths[j],reverse=True)
    while order:
        batch = [order.pop()]
        while order and len(batch)<size and (len(batch)+1)*lengths[order[-1]]<=limit:
            batch.append(order.pop())
        padded += len(batch)*lengths[batch[-1]]
    assert padded == c.get("padded",c.get("padded_input"))
    if generation is not None:
        # Reproduce stable ordering among equal lengths, which can affect generation padding.
        order = list(reversed(sorted(range(len(lengths)), key=lambda j:lengths[j])))
        while order:
            batch = [order.pop()]
            while order and len(batch)<size and (len(batch)+1)*lengths[order[-1]]<=limit:
                batch.append(order.pop())
            steps += len(batch) * max(generation[j] for j in batch)
        assert c["generated"]==sum(generation) and c["padded_output"]==steps


def check_writer(tok, archive, timing):
    docs,index,notes = archive
    end = len(docs)//4
    first = timing["writer"][0]["calls"]
    for block, c, k, stop, offset in zip((notes[:first],notes[first:]),timing["writer"],
                                         (0,end),(end,len(docs)),(0,first),strict=True):
        rebased = [{key:(val if key=="stamp" else val-offset) for key,val in link.items()} for link in index[k:stop]]
        writers(tok,docs[k:stop],rebased,block)
        batch_cost(c,[r["width"] for r in block],64,12288,
                   generation=[len(r["ids"])+int(r["end"] is not None) for r in block])


def rerank(choices):
    initial = list(choices)
    by_note = sorted(initial,key=lambda s:choices[s]["note"][0])
    by_body = sorted(initial,key=lambda s:choices[s]["source"][0])
    def best(eligible):
        return next((s for s in by_body if s in eligible), None)
    def cost(ids,view="source"):
        return sum(choices[i][view][1] for i in ids)
    positions = cost(initial,"note")
    spend = positions+cost(by_note[:4])
    count = max(i for i in range(len(initial)+1) if cost(initial[:i])<=spend)
    subsets = dict(source=initial,lex4=initial[:4],open2=by_note[:2],open4=by_note[:4],budget=initial[:count])
    picks = {k:best(v) for k,v in subsets.items()}
    picks.update(lex=next(iter(initial),None),note=next(iter(by_note),None))
    charges = {k:cost(v)+(positions if k.startswith("open") else 0) for k,v in subsets.items()}
    return dict(picks=picks,count=count,notes=by_note,costs=dict(charges,lex=0,note=positions))


def ranks(tok, archive, routes, path, stage, c):
    docs, index, notes = archive
    sep = len(encode(tok,"\n\n"))
    examples = lines(path/f"losses_{stage}.jsonl")
    widths = [len(x["context"])+sep+len(x["suffix"])-1 for x in examples]
    batch_cost(c,widths,24,4608,suffix=[len(x["suffix"]) for x in examples])
    seen = {}
    for r in routes:
        if r["stage"] != stage:
            continue
        suffix = encode(tok,masked(r["cue"]))
        assert suffix and suffix==r["suffix"]
        for key,arm in (("book","hint"),("global_search","global")):
            scores = {}
            for pos,h in enumerate(r[key]["hits"]):
                i = h["stamp"]-1
                assert h["rank"]==pos and 0 <= i < r["at"]
                src = docs[i]
                past = masked(src["body"])
                if src["alt"]:
                    assert masked(src["alt"])==past
                facts = {"source":encode(tok,past),"note":notes[index[i]["masked"]]["ids"]}
                scores[i+1] = {}
                for view,context in facts.items():
                    j = h[view+"_id"]
                    ex = examples[j]
                    assert ex["context"]==context and ex["suffix"]==suffix
                    assert seen.setdefault((tuple(context),tuple(suffix)),j)==j
                    assert len(ex["nll"])==len(suffix) and min(ex["nll"])>=0
                    loss = math.fsum(ex["nll"])/len(suffix)
                    assert loss==h[view] and math.isfinite(loss)
                    assert widths[j]==h[view+"_width"]
                    scores[i+1][view] = loss,widths[j]
            assert len(scores)==len(r[key]["hits"])
            assert rerank(dict(list(scores.items())[:16]))==r[arm]
            if arm=="global" and stage=="final":
                assert rerank(scores)==r["wide"]
    assert sorted(seen.values())==list(range(len(examples)))
    return len(examples)


def recount(qs, routes, reads, joins, data):
    by_name, by_view, ranking, changes = [defaultdict(Counter) for _ in range(4)]
    subjects = defaultdict(list)
    for r in reads:
        by_name[r["stage"]+"/"+r["arm"]].update(n=1,hit=r["hit"],names=r["individual"],
            accepted=r["accepted"],cities=r["cities"],strict=r["strict"],answer=r["answer"],literal=r["copy"])
    for r in joins:
        subjects[r["i"],r["arm"]+"/"+r["view"]].append(r)
    for (i,key), rows in subjects.items():
        assert len(rows)==2
        by_view[key].update(n=1,strict=all(r["strict"] for r in rows),answer=all(r["answer"] for r in rows),
            visible=all(r["visible"] for r in rows), literal=all(r["literal"] for r in rows),
            individual=sum(r["individual"] for r in rows))
    assert data["groups"]==by_name and data["direct"]==by_view
    table = {(r["i"],r["stage"]):r for r in routes}
    linked = {(r["i"],r["arm"]):int(r["strict"]) for r in reads if r["stage"]=="final"}
    sample = {}
    for q in qs:
        i, s = q["i"], q["stamp"]
        for stage in ("early","eight","longer","final"):
            r = table[i,stage]
            for key in ("hint","global","wide"):
                if key not in r:
                    continue
                policy = r[key]
                values = policy["picks"]
                trace = r["book" if key=="hint" else "global_search"]
                candidates = trace["candidates"]
                pool = [v["stamp"] for v in trace["hits"][:64 if key=="wide" else 16]]
                exact, again = (s==values[m] for m in ("source","open4"))
                tally = ranking[stage+"/"+key]
                tally.update(n=1,reached=s in candidates,candidates=len(candidates),reads=trace["reads"],
                    matched=s in pool,slots=len(pool),note4=s in policy["notes"][:4],prefix=policy["count"],
                    retained=exact and again,lost=exact and not again,gained=again and not exact)
                tally.update({k:int(v==s) for k,v in values.items()})
                tally.update({"tokens_"+k:v for k,v in policy["costs"].items()})
        for arm in ("hint","global"):
            for a,b in (("early","final"),("eight","longer"),("longer","final"),("eight","final")):
                x,y = [table[i,step][arm]["picks"]["open4"] for step in (a,b)]
                changes[arm+"/"+a+"/"+b].update(n=1,changed=x!=y,fix=x!=s and y==s,
                                                regression=x==s and y!=s,both=x==s and y==s)
        p = table[i,"final"]["hint"]
        base = int(p["picks"]["source"]==s)
        main = int(p["picks"]["open4"]==s)
        note,body = [int(all(r["strict"] for r in subjects[i,"oracle/"+v])) for v in ("note","source")]
        sample[i] = dict(retained=(main*base,base),direct=(note*body,body),
            primary=(linked[i,"hint"]-linked[i,"global"],1),
            positions=(p["costs"]["open4"],p["costs"]["source"]))
        for k in ("source","lex4","budget"):
            sample[i]["source_vs_"+k] = (main-int(p["picks"][k]==s),1)
    assert data["ranking"]==ranking and data["changes"]==changes
    rng = random.Random(6102)
    ids = [q["i"] for q in qs]
    strata = [[q["i"] for q in qs if q["band"]==b] for b in range(3)]
    draws = [ids] + [sum([rng.choices(group,k=len(group)) for group in strata],[]) for _ in range(5000)]
    assert set(sample[ids[0]])==set(data["intervals"])
    for key,expected in data["intervals"].items():
        a = {i:r[key][0] for i,r in sample.items()}
        b = {i:r[key][1] for i,r in sample.items()}
        values = []
        for indices in draws:
            top = sum(map(a.__getitem__,indices))
            bottom = sum(map(b.__getitem__,indices))
            values.append(top/bottom if bottom else None)
        limits = [None,None]
        if None not in values[1:]:
            ordered = sorted(values[1:])
            limits = [ordered[124],ordered[4875]]
        assert [values[0],*limits]==expected
    if len(qs)==24:
        assert not by_name["final/stale"]["answer"] and not by_name["final/wrong"]["answer"]
        for group in strata:
            trial = sum(linked[i,"oracle"] for i in group)
            fixtures = sum(all(r["strict"] for r in subjects[i,"oracle/fixture"]) for i in group)
            print("pilot band",group[0]//136,"name",trial,"direct",fixtures,"of",len(group))
            assert trial>=6 and fixtures>=6
        assert by_name["final/oracle"]["strict"]>=22 and by_view["oracle/fixture"]["strict"]>=22


def audit(path, tok, directory):
    timing = json.loads((path/"timing.json").read_text())
    assert timing["revision"]==REV
    archive = [lines(path/(k+".jsonl")) for k in ("docs","index","notes")]
    qs = lines(path/"queries.jsonl")
    routes = lines(path/"routes.jsonl")
    assert len(routes)==4*len(qs)
    check_writer(tok,archive,timing)
    print("checked",len(archive[2]),"generated notes",flush=True)
    totals = {}
    for stage in ("early","eight","longer","final"):
        totals[stage] = ranks(tok,archive,routes,path,stage,timing["likelihood"][stage])
        print("checked",stage,totals[stage],"likelihoods",flush=True)
    for stage,c in timing["reader"].items():
        batch_cost(c,[r["width"] for r in lines(path/f"logits_{stage}.jsonl")],48,6144)
    reads,joins,prompts = audit_reads(tok,path,archive,qs,routes,timing)
    print("checked prompts",prompts,flush=True)
    data = json.loads((path/"scores.json").read_text())
    recount(qs,routes,reads,joins,data)
    print("verified",path.name,len(reads),"reads",len(joins),"direct versions",sum(totals.values()),"scores")
    if directory:
        import pickup_check_search
        summary = pickup_check_search.audit(path)
        assert summary["writes"]==timing["directory"]["writes"]
        print("directory",summary,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("data","corpus","out","model"):
        p.add_argument(name,type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--skip-directory",action="store_true")
    args = p.parse_args()
    assert __debug__ and digest(args.model/"tokenizer.json")==FILES["tokenizer.json"]
    tok = Tokenizer.from_file(str(args.model/"tokenizer.json"))
    modes = ["pilot"] if args.pilot else ["pilot","run"]
    verify(args.data,args.corpus,args.out,modes)
    for mode in modes:
        audit(args.out/mode,tok,not args.skip_directory)
