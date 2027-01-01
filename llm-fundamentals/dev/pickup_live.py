"""Drive the real memory command offline, without passing benchmark metadata to inference."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time

from memory_fetch import digest
from reading_audit import lines


PHASES = ("early","eight","longer","final")
CLI = Path(__file__).resolve().parents[2]/"memory"


def commands(root):
    """Only public inputs cross the subprocess boundary."""
    qs = {q["i"]:q for q in lines(root/"queries.jsonl")}
    routes = {(r["i"],r["stage"]):r for r in lines(root/"routes.jsonl")}
    for stage in PHASES:
        for i,q in qs.items():
            row = routes[i,stage]
            at = row["at"]+(16 if stage=="early" else 32)
            command = ["resume",row["cue"],"--mode","book","--label",q["label"],
                       "--rank","note","--reopen","4","--at",str(at)]
            if stage in ("early","final"):
                command.extend(["--names",*q["pair"],"--follow","city"])
            yield dict(i=i,stage=stage,command=command)


def run(root, model, work, *, archive=None, early_only=False):
    begin = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        db = Path(folder)/"notebook.db"
        origin = root/"notebook.db" if archive is None else archive
        shutil.copyfile(origin,db)
        pin = digest(origin)
        assert digest(db)==pin
        print("notebook",pin,flush=True)
        with subprocess.Popen([str(CLI),db,"stream","--model",model],text=True,
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
            with (work/"live.jsonl").open("x") as outputs, (work/"times.jsonl").open("x") as times:
                for j,req in enumerate(commands(root),1):
                    if early_only and req["stage"]!="early":
                        break
                    start = time.monotonic()
                    print(json.dumps(req["command"]),file=proc.stdin,flush=True)
                    line = proc.stdout.readline()
                    duration = time.monotonic()-start
                    assert line, (j, "no response")
                    obj = json.loads(line)
                    assert obj["line"]==j and obj["ok"],(j,obj)
                    print(json.dumps(dict(req,output=obj["result"]),allow_nan=False),file=outputs)
                    print(json.dumps(dict(i=req["i"],stage=req["stage"],seconds=duration)),file=times)
                    if j==1 or j%48==0:
                        print(j,req["stage"],round(time.monotonic()-begin,2),"s",flush=True)
                        outputs.flush()
                        times.flush()
            proc.stdin.close()
            assert proc.wait(timeout=90)==0
        assert digest(db)==pin
    return time.monotonic()-begin


def check(root, work):
    panel = json.loads((root/"panel.json").read_text())
    split = panel["cutoffs"][0]
    visits = lines(root/"visits.jsonl")
    docs = lines(root/"docs.jsonl")
    qs = {q["i"]:q for q in lines(root/"queries.jsonl")}
    routes = {(r["i"],r["stage"]):r for r in lines(root/"routes.jsonl")}
    reads = {(r["i"],r["stage"]):r for r in lines(root/"reads.jsonl") if r["arm"]=="hint"}
    observations = lines(work/"live.jsonl")
    times = lines(work/"times.jsonl")
    def clock(p):
        return p+16+16*(p>split)
    report = {stage:Counter() for stage in PHASES}
    mismatches = []
    by_band = Counter()
    for req,row,elapsed in zip(commands(root),observations,times,strict=True):
        i,stage = req["i"],req["stage"]
        assert req.items()<=row.items() and (i,stage)==(elapsed["i"],elapsed["stage"])
        r = row["output"]
        trace = routes[i,stage]
        q = qs[i]
        at = clock(trace["at"])
        assert r["trace"]["at"]==r["at"]==at
        hits = trace["book"]["hits"]
        ids = [clock(h["stamp"]) for h in hits]
        assert [h["stamp"] for h in r["trace"]["hits"]]==ids
        assert r["trace"]["candidates"]==list(map(clock,trace["book"]["candidates"]))
        assert len(ids)==16 and len(r["ranking"])==16 and len(r["reopened"])==4
        assert set(ids)=={x["stamp"] for x in r["ranking"]}
        assert {x["stamp"] for x in r["ranking"][:4]}=={x["stamp"] for x in r["reopened"]}
        for order in ("ranking","reopened"):
            assert r[order]==sorted(r[order],key=lambda x:(x["nll"],ids.index(x["stamp"])))
        assert r["gap"]==r["reopened"][1]["nll"]-r["reopened"][0]["nll"]
        chosen = r["reopened"][0]["stamp"]
        original = next(h["stamp"] for h in hits if clock(h["stamp"])==chosen)
        passage, = r["passages"]
        assert passage==dict(stamp=chosen,label=q["label"],body=docs[original-1]["body"])
        same = original == trace["hint"]["picks"]["open4"]
        right = original==q["stamp"]
        reference = list(map(clock,trace["hint"]["notes"]))
        notes = [x["stamp"] for x in r["ranking"]]
        result = report[stage]
        result.update(requests=1,same_order=reference==notes,same_four=set(reference[:4])==set(notes[:4]),
                      same_source=same,live_hit=right)
        identical = same
        if stage in ("early","final"):
            trial = next(x for x in reads[i,stage]["rows"] if x["version"]==q["base"] and not x["flip"])
            name = r["answer"]
            visit = r["follow"]["fact"]
            if name is None:
                assert r["follow"]["status"]=="skipped" and visit is None
            else:
                assert r["proposals"]==[name,name] and r["in_source"] and r["follow"]["status"]=="found"
                actual = [v for v in visits if v["time"]<=at and v["name"]==name][-1]
                assert visit==dict(stamp=actual["time"],subject=name,field="city",value=actual["city"])
            v = trial["visit"]
            same_visit = visit==(dict(stamp=v["time"],subject=v["name"],field="city",value=v["city"]) if v else None)
            same_proposals = trial["proposals"]==r["proposals"]
            identical = same and same_visit and same_proposals
            result.update(same_options=same_proposals,same_visit=same_visit,identical=identical,
                          accepted=visit is not None,correct=right and name==q["pair"][q["base"]],
                          wrong_source=visit is not None and not right)
            if stage=="final":
                by_band[q["band"]]+=int(identical)
        else:
            assert r["status"]=="retrieved" and "proposals" not in r and "follow" not in r
        if not identical:
            mismatches.append(dict(i=i,stage=stage,recorded=clock(trace["hint"]["picks"]["open4"]),live=chosen))
    latency = {}
    for stage in PHASES:
        v = sorted(x["seconds"] for x in times[1:] if x["stage"]==stage)
        latency[stage]=dict(n=len(v),median=median(v),p95=v[(95*len(v)+99)//100-1])
    print("decisions",report,"final matching by band",by_band,flush=True)
    print("first",times[0]["seconds"],"s, rest",latency,"mismatches",len(mismatches),flush=True)
    if split==512:
        assert by_band.total()>=22 and all(by_band[b]>=6 for b in range(3))
    return dict(counts=report,bands=by_band,mismatches=mismatches),dict(first=times[0]["seconds"],rest=latency)


def main(stage,out,model):
    if not __debug__ or stage not in ("pilot","run","verify"):
        raise ValueError("use assertions and one of pilot, run, verify")
    out = Path(out)
    if stage=="verify":
        for mode in ("pilot","run"):
            work = out/mode/"live-replay"
            work.mkdir()
            run(out/mode,model,work)
            checked,_ = check(out/mode,work)
            reference = out/mode/"live"
            assert json.loads(json.dumps(checked))==json.loads((reference/"checked.json").read_text())
            assert digest(work/"live.jsonl")==digest(reference/"live.jsonl")
            print("Verified",mode,digest(work/"live.jsonl"),flush=True)
        return
    root = out/stage
    if stage=="run":
        pilot,_ = check(out/"pilot",out/"pilot/live")
        assert json.loads(json.dumps(pilot))==json.loads((out/"pilot/live/checked.json").read_text())
    dest = root/"live"
    dest.mkdir()
    seconds = run(root,model,dest)
    measured, latency = check(root,dest)
    (dest/"latency.json").write_text(json.dumps(dict(latency,total=seconds),indent=2)+"\n")
    (dest/"checked.json").write_text(json.dumps(measured,indent=2)+"\n")
    print("elapsed",seconds,"s",flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
