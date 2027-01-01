"""Rebuild the eight-study offline collection from local evidence, without model inference.

Run with system Python from F610 via make collection. The earlier studies
keep their own source directories. The portable checks deliberately
disable site packages and remove the repository from the module path.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from continuous_overview import EXP, VIEW, overview


def portable(folder, env):
    entries = (folder/"SHA256SUMS").read_text().splitlines()
    for record in entries:
        digest, name = record.split("  ",1)
        assert sha256((folder/name).read_bytes()).hexdigest()==digest
    with tempfile.TemporaryDirectory() as tmp:
        unpack = Path(tmp)/"continuous-memory"
        with zipfile.ZipFile(folder/"continuous-memory.zip") as package:
            assert package.testzip() is None
            for item in package.infolist():
                path = Path(item.filename)
                assert path.parts[0]=="continuous-memory" and ".." not in path.parts
                if path.name=="memory":
                    assert (item.external_attr>>16)&0o111
            package.extractall(tmp)
        for file in folder.glob("*.html"):
            assert (unpack/file.name).read_bytes()==file.read_bytes()
        clean = dict(env,PYTHONPATH="",PYTHONDONTWRITEBYTECODE="1")
        command = [sys.executable,"-B","-S",str(unpack/"llm-fundamentals/dev/reading_cli.py")]
        def call(*args, text=None):
            return subprocess.check_output([*command,*args],cwd=tmp,env=clean,text=True,input=text)

        demo = json.loads(call("--demo","--json"))
        assert demo["restored"] and demo["missing"]["context"]["status"]=="clarify"
        assert demo["before"]["context"]["sources"]==[1,2]
        assert demo["after"]["context"]["sources"]==[1,6]
        assert "#7 Lily" in call("--demo","--console",text="fact Lily city Oslo\nhistory Lily city\nexit\n")
        db = "day.db"
        call(db,"init","--pairs")
        req = ["resume","red journal","--mode","book","--label","reading",
               "--include","Iris","city","--question","Where is Iris?"]
        requests = [["add","Iris found the red journal.","--label","reading"],
                    ["fact","Iris","city","Boston"],req,["fact","Iris","city","Chicago"],
                    req,req+["--at","2"],["status"]]
        commands = "".join(json.dumps(c)+"\n" for c in requests)
        output = list(map(json.loads,call(db,"stream",text=commands).splitlines()))
        assert len(output)==len(requests) and all(x["ok"] for x in output)
        r = [x["result"] for x in output]
        assert r[2]==r[5] and r[2]["context"]["sources"]==[1,2] and r[4]["context"]["sources"]==[1,3]
        assert "Chicago" not in r[2]["context"]["message"]["content"]
        assert "Chicago" in r[4]["context"]["message"]["content"] and r[-1]["at"]==3
        saved = json.loads(call(db,"--json","snapshot","saved.db"))
        assert sha256((Path(tmp)/"saved.db").read_bytes()).hexdigest()==saved["sha256"]
        assert json.loads(call("saved.db","--json","verify"))==saved["checks"]
        assert json.loads(call("saved.db","--json",*req))==r[4]
        assert "#3 Iris" in call("saved.db","console","--read-only",text="history Iris city\n")
        x = json.loads(call(db,"--json","timeline","-k","2","--at","2"))
        assert [r["kind"] for r in x["timeline"]]==["passage","fact"]
        new = json.dumps(["fact","Iris","city","Oslo","--if-at","3"])+"\n"
        a,b = map(json.loads,call(db,"stream",text=new+new).splitlines())
        assert a["result"]["added"]==4 and not b["ok"] and "found #4" in b["error"]
        assert "#4 Iris" in call(db,"timeline") and "#4 Iris" not in call("saved.db","timeline")
    print("Verified checksums, portable files, CPU demo, console, stream, history and snapshot.",flush=True)


def collection(args):
    if not __debug__:
        raise ValueError("enable assertions for release checks")
    data,out,corpus,model,pages = (Path(a).resolve() for a in args)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    # Nested makes must use each study's saved inputs, never F610's overrides.
    for key in ("MAKEFLAGS","MAKEOVERRIDES","MFLAGS","OUT","SRC","SPLIT","AUDIT_FLAGS",
                "HTML","PAGE","PAGES","PICKUP_WRITER_UNTIL"):
        env.pop(key,None)
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        for i,directory in EXP.items():
            cmd = ["make","test","audit",f"DATA={data}",f"MODEL={model}",f"CORPUS={corpus}"]
            if i==610:
                cmd.append(f"OUT={out}")
            if i in VIEW:
                name = stage/(VIEW[i]+".html")
                cmd.extend(["page",f"PAGE={name}",f"HTML={name}"])
            subprocess.run(cmd,check=True,cwd=directory,env=env)
        overview(out,stage)
        portable(stage,env)
        for script,params in (("view_test.cjs",[stage/"pickup.html",out/"run"]),("overview_test.cjs",[stage])):
            subprocess.run(["node",script,*params],check=True,cwd=EXP[610],env=env)
        pages.mkdir(exist_ok=True,parents=True)
        for src in sorted(stage.iterdir(),key=lambda p:p.name=="SHA256SUMS"):
            shutil.copy2(src,pages/src.name)
            assert (pages/src.name).read_bytes()==src.read_bytes()
        print("Verified collection at",pages,flush=True)


if __name__=="__main__":
    collection(sys.argv[1:])
