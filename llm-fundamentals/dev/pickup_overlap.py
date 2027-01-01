"""One live pilot notebook. Append observations as the GPU backfills an older prefix."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import time

from pickup_writer import BATCH, BLOCK, CLI, Stream, join, live, rows, write


def run(pilot,model,folder,path):
    docs = rows(pilot/"docs.jsonl")
    visits = rows(pilot/"visits.jsonl")
    assert len(docs)==2048 and len(visits)==32 and BLOCK==256
    results = []
    started = time.monotonic()

    with live(path,model,folder) as cpu, (folder/"background.jsonl").open("x") as log:
        # Keep weights inaccessible to the foreground CLI. Only the summarizer uses them.
        cpu.args[-1] = path.parent/"no-reader"
        gpu = Stream(path,model,log)
        def status():
            state = cpu("status")
            return state["writers"][0]["ready"] if state["writers"] else 0

        def facts(entries):
            for r in entries:
                assert cpu("fact",r["name"],"city",r["city"])==dict(added=r["time"])

        def append(i):
            doc = docs[i]
            stamp = i+1+(16 if i<512 else 32)
            assert cpu("add","--label",doc["label"],"--",doc["body"])==dict(added=stamp)
            passage, = cpu("open",stamp)["passages"]
            assert passage==dict(stamp=stamp,label=doc["label"],body=doc["body"])

        def versions():
            for r in visits:
                cut = 528 if r["time"]<=16 else 544
                value = cpu("lookup",r["name"],"city","--at",cut)
                assert value==dict(at=cut,fact=dict(stamp=r["time"],subject=r["name"],
                                                    field="city",value=r["city"]))

        facts(visits[:16])
        for i in range(BLOCK):
            append(i)
        assert cpu("index")["indexed"]==BLOCK+16
        try:
            with ThreadPoolExecutor(max_workers=1) as worker:
                for n in range(BLOCK,len(docs)+1,BLOCK):
                    cut = n+(16 if n<=512 else 32)
                    assert status()==n-BLOCK
                    assert cpu("status")["at"]==cut
                    start = time.monotonic()
                    task = worker.submit(gpu,"summarize","--at",cut,"--whole-batches")
                    row = dict(cut=cut,during=0)
                    if n<len(docs):
                        # Confirm overlap from committed rows, not dispatch or process times.
                        while (ready:=status())==n-BLOCK:
                            if task.done():
                                task.result()
                                raise AssertionError("foreground did not observe a partial backfill")
                            time.sleep(.05)
                        assert n-BLOCK<ready<n and ready%BATCH==0
                        row.update(first=ready,seconds_to_first=time.monotonic()-start)
                        if n==512:
                            facts(visits[16:])
                            versions()
                            row["after_updates"]=status()
                            assert row["after_updates"]<n
                        for i in range(n,n+BLOCK):
                            append(i)
                            last = status()
                            assert ready<=last<=n and last%BATCH==0
                            ready = last
                            row["during"] += int(last<n)
                        assert row["during"]>0
                        row.update(after_writes=ready,seconds_to_append=time.monotonic()-start)
                    summary = task.result()
                    assert summary["at"]==summary["through"]==cut
                    assert summary["added_notes"]==BLOCK and summary["remaining"]==0
                    now = cpu("status")
                    assert now["writers"][0]["remaining"]==(BLOCK if n<len(docs) else 0)
                    assert now["passage_count"]==min(n+BLOCK,len(docs))
                    assert status()==n
                    row.update(seconds=time.monotonic()-start)
                    results.append(row)
                    print(row,flush=True)
        finally:
            gpu.close()
        versions()
        assert cpu("status")["at"]==2080
        assert cpu.starts==gpu.starts==1
    integrity = json.loads(subprocess.check_output([str(CLI),path,"--json","verify"]))
    checks = join(path,pilot/"writer/incremental.db",len(docs),folder)
    result = dict(turns=results,during=sum(r["during"] for r in results),
                  checks=checks,integrity=integrity,seconds=time.monotonic()-started)
    write(folder,"checked",result)
    assert checks["different_passages"]==0
    print("Writes and reads completed during backfill",result["during"],"of",len(docs)-BLOCK)
    print("All original rows and both note views reproduced.",flush=True)


if __name__=="__main__":
    if not __debug__:
        raise ValueError("run with assertions enabled")
    pilot,model = map(Path,sys.argv[1:])
    folder = pilot/"overlap"
    folder.mkdir()
    with tempfile.TemporaryDirectory() as temp:
        run(pilot,model,folder,Path(temp)/"day.db")
