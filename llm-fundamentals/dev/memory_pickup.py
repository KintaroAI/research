"""F610. Rebuild one context across interruptions, then use a name to read a second fact."""
from __future__ import annotations

from pathlib import Path
import shutil
import sys
import time
from tempfile import TemporaryDirectory

import torch

from memory_fetch import digest
from memory_reader import Reader, load, save
from memory_reading import write
from reading_gpu import evaluate
from reading_notes import records
from reading_panel import NAMES
from pickup_panel import panel
from pickup_questions import follow, join, prepare, supported
from pickup_rank import rank
from pickup_scores import aggregate
from pickup_search import build, routes
from pickup_visits import CITIES, Timeline, check_timeline, visits


SPEC = Path(__file__).resolve().parents[1] / "tasks/00598-memory-pickup.json"
STAGES = ("early","eight","longer","final")
FILES = ["panel.json","scores.json"] + [f + ".jsonl" for f in
         ("docs","queries","visits","index","notes","routes","reads","joins",
          "logits_early","logits_final", *("losses_" + s for s in STAGES))]


def writer(reader, docs, pilot):
    index, notes, costs = [], [], []
    cut = len(docs)//4
    for block in (docs[:cut],docs[cut:]):
        links, extra, cost = records(reader,block,NAMES,pilot)
        for r in links:
            for k in ("masked","body","alt"):
                if k in r:
                    r[k] += len(notes)
        index.extend(links)
        notes.extend(extra)
        costs.append(cost)
        print("writer",cost,flush=True)
    assert [x["stamp"] for x in index] == list(range(1,len(docs)+1))
    return index, notes, costs


def qualify(qs, info, timeline, reads, joins, entries, checked):
    assert len(qs)==24 and info["bands"]==[8,8,8]
    names = {r["i"]:r for r in reads if r["stage"]=="final" and r["arm"]=="oracle"}
    fixtures = {(r["i"],r["version"]):r for r in joins if r["view"]=="fixture"}
    assert {q["pair"][v] for q in qs for v in (0,1)} == set(NAMES)
    assert len(fixtures)==48 and len(names)==24 and len(entries)==96
    passed = {i:all(fixtures[i,v]["strict"] for v in (0,1)) for i in names}
    assert sum(passed.values())>=22 and sum(x["strict"] for x in names.values())>=22
    for band in range(3):
        cases = [q["i"] for q in qs if q["band"]==band]
        assert sum(passed[i] for i in cases)>=6 and sum(names[i]["strict"] for i in cases)>=6
    for method in ("wrong","stale"):
        d = [r for r in reads if r["arm"]==method]
        assert len(d) == 24 and not any(r["strict"] or r["answer"] for r in d)
    for q in qs:
        i = q["i"]
        for version in (0,1):
            for flip in (False,True):
                v = timeline.lookup(q["pair"][version],timeline.time(timeline.total),q["pair"],flip)
                s = timeline.time(q["stamp"])
                assert supported(s,v,s,v) and not supported(s+1,v,s,v)
                assert not supported(s,dict(v,time=v["time"]-1),s,v)
                assert not supported(s,dict(v,name=q["pair"][1-version]),s,v)
    for row in entries:
        for arm in ("global","hint"):
            p = row[arm]
            assert p["costs"]["budget"] <= p["costs"]["open4"]
    return dict(stories=len(qs), foils=info["foils"], timeline=checked, direct=len(passed),
                name=len(names), near=8, middle=8, far=8, stale=24, wrong=24,
                damage=len(qs), budget=len(entries), checks=len(entries))


def execute(reader, source, corpus, root, pilot, keep_db=True):
    root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    assert len({reader.single(city) for city in CITIES}) == len(CITIES)
    docs, qs, info = panel(source,corpus,pilot)
    calendar = visits(qs,len(docs),pilot)
    timeline = Timeline(calendar,len(docs))
    checked = check_timeline(docs,qs,timeline,calendar)
    save(root/"panel.json", info)
    write(root/"docs.jsonl", docs)
    write(root/"queries.jsonl", qs)
    write(root/"visits.jsonl", calendar)
    for key in ("docs","queries"):
        assert digest(root/(key+".jsonl")) == info[key+"_sha256"]
    print("panel",info,"seconds",time.monotonic()-start,flush=True)
    index, notes, writers = writer(reader, docs, pilot)
    assert len(notes) == info["writer_inputs"]
    write(root/"index.jsonl", index)
    write(root/"notes.jsonl", notes)
    save(root/"writer.json",writers)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"library.db"
        directory = build(path,docs)
        if keep_db:
            shutil.copyfile(path, root/path.name)
            assert digest(root/path.name) == digest(path)
        t = time.monotonic()
        entries = list(routes(path,docs,qs,pilot))
        directory["search_seconds"] = time.monotonic()-t
        print("directory",directory,flush=True)
    likelihood, decision = {}, {}
    reads, joins = [], []
    for stage in STAGES:
        rows = [r for r in entries if r["stage"]==stage]
        examples, cost = rank(reader,docs,index,notes,rows,pilot)
        write(root/f"losses_{stage}.jsonl", examples)
        likelihood[stage] = cost
        print("likelihood",stage,cost,flush=True)
        if stage not in ("early","final"):
            continue
        prompts, names, direct = prepare(rows,qs,docs,index,notes,timeline,pilot)
        print("reading",stage,len(prompts),"distinct prompts",flush=True)
        logs, decision[stage] = evaluate(reader,prompts,pilot)
        write(root/f"logits_{stage}.jsonl",logs)
        qmap = {q["i"]:q for q in qs}
        for name in names:
            q = qmap[name["i"]]
            reads.append(follow(name,q,logs,timeline))
            if stage=="final" and name["arm"]=="oracle":
                reads.append(follow(name,q,logs,timeline,stale=True))
        joins.extend(join(r,qmap[r["i"]],logs,timeline) for r in direct)
        print("answered",stage,decision[stage],flush=True)
    write(root/"routes.jsonl",entries)
    write(root/"reads.jsonl",reads)
    write(root/"joins.jsonl",joins)
    scores = aggregate(qs,entries,reads,joins)
    save(root/"scores.json",scores)
    duration = time.monotonic()-start
    save(root/"timing.json",dict(writer=writers,directory=directory,likelihood=likelihood,
         reader=decision,peak=torch.cuda.max_memory_allocated(),seconds=duration,**reader.info))
    for part in ("groups","direct"):
        print(part, {k:v["strict"] for k,v in scores[part].items()},flush=True)
    print("intervals",scores["intervals"],"elapsed",duration,flush=True)
    if pilot:
        counts = qualify(qs,info,timeline,reads,joins,entries,checked)
        save(root/"preflight.json",dict(spec_sha256=digest(SPEC),observations=[
            dict(group=k,count=v,metric="errors",value=0) for k,v in counts.items()],
            scores=digest(root/"scores.json"),**reader.info))


def main(stage, model, src, corpus, output):
    if not __debug__ or stage not in ("pilot","run","verify"):
        raise ValueError("expected pilot, run or verify with assertions enabled")
    reader = Reader(model)
    assert all(not p.requires_grad for p in reader.net.parameters())
    out = Path(output)
    if stage != "pilot":
        info = load(out/"pilot/preflight.json")
        assert info["spec_sha256"] == digest(SPEC) and info["scores"] == digest(out/"pilot/scores.json")
        assert all(info[k]==v for k,v in reader.info.items())
        observations = {x["group"]:x for x in info["observations"]}
        spec = load(SPEC)
        for kind in ("input","control","measurement"):
            for rule in spec[kind]:
                e = observations[rule["group"]]
                assert e["count"] >= rule["min_count"] and e["value"]==0
    if stage != "verify":
        execute(reader,src,corpus,out/stage,stage=="pilot")
        return
    with TemporaryDirectory() as tmp:
        for mode in ("pilot","run"):
            root = Path(tmp)/mode
            execute(reader,src,corpus,root,mode=="pilot",keep_db=False)
            for file in FILES:
                assert digest(root/file) == digest(out/mode/file),file
                print("Verified",mode,file,digest(root/file),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
