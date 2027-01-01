"""F608. Reopen a story after unrelated observations. Test two choices in both orders."""
from pathlib import Path
import json
import shutil
import sys
from tempfile import TemporaryDirectory
import time

from memory_fetch import digest
from memory_reader import Reader,load,save
from reading_panel import panel
from reading_routes import fill,routes
from reading_cases import make_reads,Requests,resolve
from reading_gpu import evaluate
from reading_scores import metrics,pilot_checks

SPEC=Path(__file__).resolve().parents[1]/"tasks/00596-memory-reading.json"
RESULTS=("docs.jsonl","queries.jsonl","routes.jsonl","reads.jsonl","logits.jsonl","scores.json")


def write(path,rows):
    with path.open("x") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")


def execute(reader,src,corpus,root,pilot):
    root.mkdir(parents=True,exist_ok=False)
    t=time.monotonic()
    docs,queries=panel(src,corpus,pilot)
    write(root/"docs.jsonl",docs)
    write(root/"queries.jsonl",queries)
    cuts=[len(docs)//4,len(docs)//2,len(docs)]
    print("prepared",len(docs),"passages",len(queries),"questions",round(time.monotonic()-t,2),"s")
    with TemporaryDirectory() as work:
        first,second=(Path(work)/name for name in ("library.db","complement.db"))
        views,base=fill(first,docs,queries,cuts,False)
        _,alternate=fill(second,docs,queries,cuts,True,previous=views)
        print("wrote and checked both histories",base["postings"],"postings",round(time.monotonic()-t,2),"s")
        for p in (first,second):
            shutil.copyfile(p,root/p.name)
            assert digest(p)==digest(root/p.name)
    records=list(routes(docs,queries,views,cuts))
    write(root/"routes.jsonl",records)
    requests=Requests()
    rows=list(make_reads(docs,queries,records,requests))
    print("evaluating",len(requests.prompts),"unique prompts",len(rows)*4,"logical calls")
    logs,cost=evaluate(reader,requests.prompts,pilot=pilot)
    write(root/"logits.jsonl",logs)
    reads=[resolve(r,logs) for r in rows]
    write(root/"reads.jsonl",reads)
    s=metrics(queries,records,reads,logs)
    save(root/"scores.json",s)
    save(root/"timing.json",dict(seconds=time.monotonic()-t,base=base,alternate=alternate,reader=cost,**reader.info))
    for at in cuts:
        print(at,s["routing"][str(at)])
    for arm in ("source","off","one","four","hint","group","rotate"):
        print(arm,s["groups"][str(cuts[-1])+"-"+arm])
    print("paired difference",s["delta"],"seconds",time.monotonic()-t)
    if pilot:
        counts=pilot_checks(queries,records,reads,logs,s)
        save(root/"preflight.json",dict(spec_sha256=digest(SPEC),observations=[
            dict(group=k,metric="errors",count=v,value=0) for k,v in counts.items()],
            scores=digest(root/"scores.json"),**reader.info))


def admit(reader,root):
    info=load(root/"pilot/preflight.json")
    assert info["spec_sha256"]==digest(SPEC) and info["scores"]==digest(root/"pilot/scores.json")
    assert all(info[k]==v for k,v in reader.info.items())
    entries={x["group"]:x for x in info["observations"]}
    spec=load(SPEC)
    for g in ("input","control","measurement"):
        for rule in spec[g]:
            e=entries[rule["group"]]
            assert e["count"]>=rule["min_count"] and e["value"]==0


def main(stage,model,src,corpus,out):
    if not __debug__ or stage not in ("pilot","run","verify"):
        raise ValueError("use pilot, run or verify with assertions")
    reader=Reader(model)
    assert all(not p.requires_grad for p in reader.net.parameters())
    out=Path(out)
    if stage!="pilot":
        admit(reader,out)
    if stage!="verify":
        execute(reader,src,corpus,out/stage,stage=="pilot")
        return
    with TemporaryDirectory() as tmp:
        for mode in ("pilot","run"):
            target=Path(tmp)/mode
            execute(reader,src,corpus,target,mode=="pilot")
            for filename in RESULTS:
                assert digest(target/filename)==digest(out/mode/filename)
                print("Verified",mode,filename,digest(target/filename))


if __name__=="__main__":
    main(*sys.argv[1:])
