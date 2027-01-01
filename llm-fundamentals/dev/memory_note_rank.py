"""F609. Write notes before opening the questions. Rank using the observed suffix only."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import torch

from memory_fetch import digest
from memory_reader import Reader,save,load
from memory_reading import write
from reading_clue_check import check
from reading_panel import NAMES
from reading_notes import records
from reading_note_cases import build,routes
from reading_note_views import neural_rank,prepare
from reading_gpu import evaluate
from reading_note_scores import credit,report

SPEC=Path(__file__).resolve().parents[1]/"tasks/00597-memory-note-rank.json"
PINS={
    "pilot":("87ccb661ac6b1bffca08df52c8b73813c3c0f225b96f24344e9db94c95192ca0",
             "572bbcf44dea4d1fee8d90c7e3dff23a4aded9c094afa698bdd35ffce6605a7d",
             "3f09021216cbaeac5a3d528fb695979306682cc0660de8b46e4d53ddf4805c99"),
    "run":("01fc2b57707d41416d1391d1d2090a0e000a4b9f747efda1cbdfc63699b6a632",
           "276fdc574cfa9a5a8c03fe57d55c6a3b963ad0af9436108580e3017a9c5c8280",
           "f17ab47201bc8e362dc18560d60b99870a99e5c3d441a9f4426a834149d62ffe")
}
FILES=["index","notes","routes","losses","reads","logits"]


def read(f):
    with f.open() as lines:
        return list(map(json.loads,lines))


def controls(docs,questions,reads,logs,stats,checked,notes,examples):
    g=stats["groups"]
    assert len(questions)==24 and g["oracle"]["strict"]>=22 and not g["off"]["answer"]
    for band in range(3):
        ids={q["i"] for q in questions if q["band"]==band}
        assert len(ids)==8
        assert sum(r["strict"] for r in reads if r["arm"]=="oracle" and r["i"] in ids)>=6
    # A memorized token without a witness cannot count as a supported answer.
    for row in reads:
        if row["arm"]=="oracle":
            altered=[dict(r,support=False) for r in row["records"]]
            assert not credit(dict(row,records=altered),logs)["strict"]
    assert all(len(r["nll"])==len(r["suffix"]) for r in examples)
    return dict(events=len(docs),masked=len(questions),budget=checked,index=checked,
                provided=g["oracle"]["n"],empty=g["off"]["n"],likelihood=len(examples),
                corrupted=len(questions),generation=len(notes))


def execute(reader,src,root,pilot,keep_db=True):
    root.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    for stem,pin in zip(("docs","queries","routes"),PINS[src.name],strict=True):
        assert digest(src/(stem+".jsonl"))==pin
    docs=read(src/"docs.jsonl")
    index,notes,writer=records(reader,docs,NAMES,pilot)
    write(root/"index.jsonl",index)
    write(root/"notes.jsonl",notes)
    save(root/"writer.json",writer)
    print("writer",writer,flush=True)
    questions=read(src/"queries.jsonl")
    prior=[r for r in read(src/"routes.jsonl") if r["at"]==len(docs)]
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/"library.db"
        directory=build(path,docs)
        if keep_db:
            shutil.copyfile(path,root/path.name)
            assert digest(path)==digest(root/path.name)
        then=time.monotonic()
        rows=list(routes(path,docs,questions,prior))
        directory["reference_seconds"]=time.monotonic()-then
        checked=check(docs,questions,rows)
        print("checked",checked,"lexical paths",directory,flush=True)
    losses,cost=neural_rank(reader,docs,index,notes,questions,rows,pilot)
    write(root/"routes.jsonl",rows)
    write(root/"losses.jsonl",losses)
    print("likelihood",cost,flush=True)
    prompts,requested=prepare(reader,docs,index,notes,questions,rows)
    logs,decision=evaluate(reader,prompts,pilot)
    write(root/"logits.jsonl",logs)
    reads=[credit(row,logs) for row in requested]
    write(root/"reads.jsonl",reads)
    stats=report(questions,rows,reads,logs)
    save(root/"scores.json",stats)
    save(root/"timing.json",dict(writer=writer,directory=directory,likelihood=cost,reader=decision,
         peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start,**reader.info))
    print("retained",stats["kept"],"paired intervals",stats["delta"],flush=True)
    print("wins",{k:v["strict"] for k,v in stats["groups"].items()},flush=True)
    print("elapsed",time.monotonic()-start,flush=True)
    if pilot:
        counts=controls(docs,questions,reads,logs,stats,checked,notes,losses)
        save(root/"preflight.json",dict(spec_sha256=digest(SPEC),observations=[
            dict(group=k,count=v,metric="errors",value=0) for k,v in counts.items()],
            scores=digest(root/"scores.json"),**reader.info))


def main(stage,model,source,output):
    if not __debug__ or stage not in ("pilot","run","verify"):
        raise ValueError("run the pilot, run or verify stage with assertions enabled")
    reader=Reader(model)
    assert all(not p.requires_grad for p in reader.net.parameters())
    src,out=Path(source),Path(output)
    if stage!="pilot":
        info=load(out/"pilot/preflight.json")
        assert info["spec_sha256"]==digest(SPEC) and info["scores"]==digest(out/"pilot/scores.json")
        assert all(info[k]==v for k,v in reader.info.items())
        entries={x["group"]:x for x in info["observations"]}
        spec=load(SPEC)
        for g in ("input","control","measurement"):
            for rule in spec[g]:
                e=entries[rule["group"]]
                assert e["count"]>=rule["min_count"] and e["value"]==0
    if stage!="verify":
        execute(reader,src/stage,out/stage,stage=="pilot")
        return
    with tempfile.TemporaryDirectory() as t:
        for mode in ("pilot","run"):
            temp=Path(t)/mode
            execute(reader,src/mode,temp,mode=="pilot",keep_db=False)
            for file in [f+".jsonl" for f in FILES]+["scores.json"]:
                assert digest(temp/file)==digest(out/mode/file),file
                print("Verified",mode,file,digest(temp/file),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
