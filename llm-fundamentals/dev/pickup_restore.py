"""Check whether the public snapshot keeps actual notebook decisions after restart."""
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from memory_fetch import digest
from pickup_live import CLI, commands, run
from pickup_writer import remaining, rows, write


def save(source, target):
    args = [str(CLI),source,"--json","snapshot",target]
    record = json.loads(subprocess.check_output(args,text=True))
    assert record["sha256"]==digest(target)
    actual = json.loads(subprocess.check_output([str(CLI),target,"--json","verify"],text=True))
    assert record["checks"]==actual and actual["verified"]
    assert record["at"]==actual["at"]==actual["passage_count"]+32
    assert actual["notes"]==actual["passage_count"]==actual["paired"]
    return dict(sha256=record["sha256"],checks=actual)


def inspect(root, results):
    queries = {q["i"]:q for q in rows(root/"queries.jsonl")}
    docs = rows(root/"docs.jsonl")
    visits = rows(root/"visits.jsonl")[:16]
    prefix = len(docs)//4
    updates = {r["passage"]+16 for r in rows(root/"writer/changed.jsonl")
               if r["passage"]<=prefix and r["live"][1]!=r["reference"][1]}
    early = [r for r in rows(root/"live/live.jsonl") if r["stage"]=="early"]
    requests = [r for r in commands(root) if r["stage"]=="early"]
    stored = rows(results/"live.jsonl")
    assert len(queries)==len(early)
    counts = Counter(stories=len(early),changed_ranking_notes=len(updates))
    changes = []
    for req,old,new in zip(requests,early,stored,strict=True):
        q = queries[req["i"]]
        assert req.items()<=old.items() and req.items()<=new.items()
        before,after = old["output"],new["output"]
        assert before["trace"]==after["trace"]
        assert before["at"]==after["at"]==prefix+16
        ids = [r["stamp"] for r in after["trace"]["hits"]]
        original = before["passages"][0]["stamp"]
        chosen = after["passages"][0]["stamp"]
        truth = q["stamp"]+16
        assert max(ids)<=prefix+16 and min(ids)>16
        assert after["passages"]==[dict(stamp=chosen,label=q["label"],body=docs[chosen-17]["body"])]
        assert len(ids)==len(after["ranking"])==16 and len(after["reopened"])==4
        assert sorted(ids)==sorted(r["stamp"] for r in after["ranking"])
        for k in ("ranking","reopened"):
            assert after[k]==sorted(after[k],key=lambda r:(r["nll"],ids.index(r["stamp"])))
        assert chosen==after["reopened"][0]["stamp"]
        a,b = ({x["stamp"] for x in reply["reopened"]} for reply in (before,after))
        assert b=={x["stamp"] for x in after["ranking"][:4]}
        name = after["answer"]
        fact = after["follow"]["fact"]
        if name is not None:
            assert name in q["pair"] and after["proposals"]==[name,name]
            assert re.search(r"\b"+re.escape(name)+r"\b",docs[chosen-17]["body"])
            visit, = [r for r in visits if r["name"]==name]
            assert fact==dict(stamp=visit["time"],subject=name,field="city",value=visit["city"])
        else:
            assert fact is None and after["follow"]["status"]=="skipped"
        right = q["pair"][q["base"]]
        hit = chosen==truth and name==right
        old_hit = original==truth and before["answer"]==right
        change = original!=chosen or before["proposals"]!=after["proposals"] or before["follow"]!=after["follow"]
        changed = len(set(ids)&updates)
        if not changed:
            assert before==after
        counts.update(changed_inputs=changed,queries_affected=changed>0,changed_four=a!=b,
                      changed_source=original!=chosen,changed_decision=change,source_hits=chosen==truth,
                      accepted=name is not None,wrong_source=name is not None and chosen!=truth,
                      saved_correct=old_hit,incremental_correct=hit,gain=hit and not old_hit,loss=old_hit and not hit)
        if change:
            changes.append(dict(i=q["i"],truth=truth,exported=original,incremental=chosen,
                                accepted=name,was=before["answer"],changed_inputs=changed))
    assert counts["saved_correct"]+counts["gain"]-counts["loss"]==counts["incremental_correct"]
    print("Restored writer check",counts,flush=True)
    return dict(counts=counts,changes=changes)


def main(split,base,model):
    if not __debug__ or split not in ("pilot","run"):
        raise ValueError("use assertions and a valid split")
    base = Path(base)
    root = base/split
    output = root/"restore"
    if split=="run":
        pilot = json.loads((base/"pilot/restore/checked.json").read_text())
        assert pilot["counts"]["stories"]==24
        estimate = 16*pilot["seconds"]+900
        print("Forecast",estimate,"seconds",flush=True)
        if remaining()<estimate:
            raise RuntimeError("insufficient campaign time for the full check")
    start = time.monotonic()
    output.mkdir()
    measured = json.loads((root/"writer/checked.json").read_text())
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        copies = {}
        for key,origin in (("export",root/"notebook.db"),("incremental",root/"writer/incremental.db")):
            src = tmp/(key+".db")
            target = tmp/(key+"-saved.db")
            shutil.copyfile(origin,src)
            pin = digest(origin)
            assert digest(src)==pin
            copies[key] = save(src,target)
            expected = measured["goal"] if key=="export" else measured["checks"]["notes"]
            assert copies[key]["checks"]["passage_count"]==expected
            assert digest(src)==pin
            print(key,copies[key],flush=True)
            if key=="export":
                dest = output/key
                dest.mkdir()
                run(root,model,dest,archive=target)
                assert digest(dest/"live.jsonl")==digest(root/"live/live.jsonl")
                print("Verified exported decisions",digest(dest/"live.jsonl"),flush=True)
            else:
                for name,database in (("current",src),("saved",target)):
                    dest = output/name
                    dest.mkdir()
                    run(root,model,dest,archive=database,early_only=True)
                assert digest(output/"current/live.jsonl")==digest(output/"saved/live.jsonl")
                print("Verified incremental decisions",digest(output/"saved/live.jsonl"),flush=True)
    checked = inspect(root,output/"saved")
    write(output,"checked",dict(checked,copies=copies,seconds=time.monotonic()-start))


if __name__=="__main__":
    main(*sys.argv[1:])
