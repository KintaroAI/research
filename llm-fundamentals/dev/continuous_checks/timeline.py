"""Check a local working copy against the saved F610 stream, using only the released notebook.

Run python3 timeline.py /path/to/unpacked/continuous-memory/memory /path/to/local/notebook.db
with the study inputs under MEMORY_RESULTS.
"""
import hashlib
import json
import os
from pathlib import Path
from locations import measurements
import subprocess
import sys
import time

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def test(cli,db):
    t=time.monotonic()
    root=measurements()/"run"
    assert not db.samefile(root/"notebook.db")
    initial=sha(db)
    assert initial==sha(root/"notebook.db")
    facts={x["time"]:x for x in map(json.loads,(root/"visits.jsonl").read_text().splitlines())}
    docs=[json.loads(line) for line in (root/"docs.jsonl").read_text().splitlines()]
    assert len(docs)==65536 and len(facts)==32
    n=len(docs)+len(facts)
    stream=[]
    passages=iter(docs)
    for i in range(1,n+1):
        if i in facts:
            f=facts[i]
            stream.append(dict(kind="fact",stamp=i,subject=f["name"],field="city",value=f["city"]))
        else:
            p=next(passages)
            stream.append(dict(kind="passage",stamp=i,label=p["label"],body=p["body"]))
    assert next(passages,None) is None
    pages=0
    at=n
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONPATH="",PYTHONDONTWRITEBYTECODE="1")
    with subprocess.Popen([cli,db,"stream"],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env) as proc:
        try:
            while at:
                pages += 1
                print(json.dumps(["timeline","-k","32","--at",str(at)]),file=proc.stdin,flush=True)
                r=json.loads(proc.stdout.readline())
                assert r["ok"] and r["line"]==pages
                low=max(0,at-32)
                assert r["result"]==dict(at=at,next_at=low or None,timeline=stream[low:at]),at
                at=r["result"]["next_at"]
        finally:
            proc.stdin.close()
        assert proc.wait(timeout=25)==0
    assert pages==2049
    assert initial==sha(db)
    print(json.dumps(dict(passages=len(docs),facts=len(facts),matched=n,pages=pages,archive=initial,
                          launcher=sha(cli),seconds=time.monotonic()-t),indent=2))

if __name__=="__main__":
    if not __debug__:
        raise ValueError("assertions required")
    test(*map(Path,sys.argv[1:]))
