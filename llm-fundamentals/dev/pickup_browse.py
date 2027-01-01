"""Check the public activity and version pages against a plain scan of the observations."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from memory_fetch import digest
from pickup_live import CLI
from reading_audit import lines


def inspect(root, db):
    docs = lines(root/"docs.jsonl")
    visits = lines(root/"visits.jsonl")
    n = len(docs)
    assert n in (2048,65536) and len(visits)==32
    checks = json.loads(subprocess.check_output([str(CLI),db,"--json","verify"],text=True))
    assert checks["verified"] and checks["at"]==n+32
    assert checks["passage_count"]==checks["paired"]==checks["notes"]==n
    assert checks["fact_count"]==32

    def order(i):
        return i+16+16*(i>n//4)

    cuts = [0,16,n//4+16,n//4+23,n//4+32,n+32]
    commands = [["activities","--at",str(order(i))] for i in range(n,0,-256)]
    commands += [["history",v["name"],"city","--at",str(at)] for v in visits[:16] for at in cuts]
    request = "".join(json.dumps(c)+"\n" for c in commands)
    replies = subprocess.check_output([str(CLI),db,"stream"],text=True,input=request)
    for line,(command,text) in enumerate(zip(commands,replies.splitlines(),strict=True),1):
        x = json.loads(text)
        assert x["line"]==line and x["ok"]
        r = x["result"]
        at = int(command[-1])
        assert at==r["at"]
        if command[0]=="activities":
            p = at-sum(v["time"]<=at for v in visits)
            expected = {}
            for j in range(p,p-256,-1):
                label = docs[j-1]["label"]
                expected.setdefault(label,dict(label=label,last=order(j),count=0))["count"]+=1
            assert r["scanned"]==256 and list(expected.values())==r["activities"]
            assert r["next_at"]==(order(p-256) if p>256 else None)
        else:
            assert r["history"]==[dict(stamp=v["time"],subject=v["name"],field="city",value=v["city"])
                                  for v in reversed(visits) if v["time"]<=at and command[1]==v["name"]]
            assert r["next_at"] is None
    return dict(structure=checks,activities=n//256,histories=16*len(cuts))


def main(root):
    if not __debug__:
        raise ValueError("enable assertions for the activity check")
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp)/"archive.db"
        source = root/"notebook.db"
        shutil.copyfile(source,db)
        pin = digest(source)
        assert digest(db)==pin
        report = inspect(root,db)
        assert digest(db)==pin
    print(json.dumps(dict(report,sha256=pin),indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
