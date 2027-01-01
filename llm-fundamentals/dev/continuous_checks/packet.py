"""Integration test for the actual packaged --question option. No generated prose or scoring.

For each saved live CLI call add a question AFTER the cue. Require identical
ranking. Independently reconstruct the allowed evidence or require clarification.
Use only committed originals and existing calls. No story labels or answer keys.
"""
from collections import Counter
import hashlib,json,re,shutil,sys,tempfile,time
from pathlib import Path
from locations import measurements
from arrival import Client,load
from ingest import sha

def check(cli,model,root,result):
    started=time.monotonic()
    calls=load(root/"live/live.jsonl")
    views=load(root/"docs.jsonl")
    facts=load(root/"visits.jsonl")
    # One observation clock, including both sets of facts.
    stamps={r["time"] for r in facts}
    texts=iter(views)
    events={i:next(texts) for i in range(1,len(views)+33) if i not in stamps}
    assert len(events)==len(views)
    counts=Counter()
    longest=0
    stream=hashlib.sha256()
    with tempfile.TemporaryDirectory() as tmp:
        db=Path(tmp)/"notes.db"
        shutil.copyfile(root/"notebook.db",db)
        fingerprint=sha(db)
        assert fingerprint==sha(root/"notebook.db")
        with Client(cli,db,model,True) as app:
            for j,record in enumerate(calls,1):
                cmd=record["command"]
                paired="--names" in cmd
                question="Which person was in the story, and what city are they visiting?" if paired else "What was happening before this fragment?"
                raw=record["output"]
                resp=app.run([*cmd,"--question",question])
                for k in ("at","trace","ranking","reopened","gap","rank","view","writer"):
                    assert raw[k]==resp[k],(j,k)
                at=raw["at"]
                assert at==int(cmd[cmd.index("--at")+1])
                stamp=raw["reopened"][0]["stamp"]
                p=events[stamp]
                assert stamp<=at and p["label"]==cmd[cmd.index("--label")+1]
                expected={"kind":"source","stamp":stamp,"label":p["label"],"body":p["body"]}
                selected=[]
                issue="tie" if raw["gap"]==0 else None
                if paired and not issue:
                    pos=cmd.index("--names")
                    options=cmd[pos+1:pos+3]
                    names=[n for n in options if re.search(r"\b"+re.escape(n)+r"\b",p["body"])]
                    if len(names)!=1:issue="missing or ambiguous names"
                    elif raw["proposals"]!=names*2:issue="no supported agreement"
                    else:
                        visit=max((v for v in facts if v["time"]<=at and v["name"]==names[0]),key=lambda x:x["time"])
                        selected=[dict(stamp=visit["time"],subject=names[0],field="city",value=visit["city"])]
                        assert resp["answer"]==names[0]
                packet=resp["context"]
                assert "draft" not in packet
                if issue:
                    assert packet["status"]=="clarify" and "message" not in packet and packet["request"]
                    counts["clarify: "+issue]+=1
                else:
                    assert packet["status"]=="ready" and packet["message"]["role"]=="user"
                    assert packet["sources"]==[stamp]+[r["stamp"] for r in selected]
                    message=packet["message"]["content"]
                    assert packet["bytes"]==len(message.encode())<=32768
                    longest=max(longest,packet["bytes"])
                    payload=json.loads(message.split("\n",1)[1])
                    assert payload==dict(observations=dict(as_of=at,passage=expected,facts=selected),
                                         fragment=cmd[1],question=question),j
                    counts["passage and fact" if paired else "passage only"]+=1
                stream.update(json.dumps(packet,sort_keys=True).encode()+b"\n")
                if j%96==0:print("Checked",j,"messages",round(time.monotonic()-started,1),"s",flush=True)
        assert sha(db)==fingerprint
    assert len(calls)==sum(counts.values())==(96 if root.name=="pilot" else 1536)
    data=dict(requests=len(calls),counts=counts,longest_bytes=longest,messages=stream.hexdigest(),
              archive=fingerprint,seconds=time.monotonic()-started)
    with result.open("x") as f:json.dump(data,f,indent=2)
    print("Passed",root.name,data,flush=True)

if __name__=="__main__":
    if not __debug__:raise ValueError("assertions required")
    cli,model,dest=map(lambda x:Path(x).resolve(),sys.argv[1:])
    for name in ("pilot","run"):
        check(cli,model,measurements()/name,dest/("packet-"+name+".json"))
