"""Render timing and evidence from the checked commands. No inference."""
from __future__ import annotations

import json
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as f:
        for row in f:
            yield json.loads(row)


def example(root, evidence):
    outcome = load(evidence/"arrival-run"/"arrival.json")
    visits = {v["time"]:v for v in lines(root/"run/visits.jsonl")}
    calls = {r["i"]:r for r in lines(root/"run/restore/saved/live.jsonl")}
    assert outcome["verified"]["verified"] and outcome["equal"]["different_passages"]==0
    assert outcome["replayed"]==len(calls)==384
    assert len(outcome["versions"])==16
    rows = {}
    for n,item in enumerate(outcome["versions"],outcome["from_at"]):
        assert item["before"]==n and item["after"]==n+1
        assert item["outstanding"] and 0 < item["commit"] < item["response"]
        row = calls[item["request"]]
        response = row["output"]
        name = item["name"]
        assert row["stage"]=="early" and response["answer"]==name and name not in rows
        assert response["follow"]["fact"]==item["prior"]
        passage, = response["passages"]
        assert passage["stamp"]<=outcome["from_at"]
        assert item["new"]["stamp"]==n+1
        for when,kind in [(n,"prior"),(n+1,"new")]:
            latest = max(i for i,v in visits.items() if i<=when and v["name"]==name)
            assert item[kind]==dict(subject=name,field="city",stamp=latest,value=visits[latest]["city"])
        start = row["command"].index("--names")+1
        options = row["command"][start:start+2]
        assert name in options and response["proposals"]==[name,name]
        rows[name] = dict(item,cue=row["command"][1],passage=passage,options=options)
    return dict(records=rows,replayed=outcome["replayed"],added=outcome["overlap"],
                counts=outcome["verified"])


def build(root,evidence,target):
    if not __debug__:
        raise ValueError("Use assertions when building the page")
    template = Path(__file__).with_suffix(".html").read_text()
    data = example(root,evidence)
    payload = json.dumps(data,separators=(",",":")).replace("<",r"\u003c")
    assert template.count("%%DATA%%")==1
    target.write_text(template.replace("%%DATA%%",payload))
    print("Checked",len(data["records"]),"mid-request changes and wrote",target)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
