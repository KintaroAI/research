"""Optional single-GPU reproduction from the offline kit, outside the source tree."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from memory_fetch import digest
import pickup_live


def extract(archive, path):
    """Only install code from this build that matches the local checkout."""
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        for info in bundle.infolist():
            name = Path(info.filename)
            if name.parts[0]!="continuous-memory" or ".." in name.parts:
                raise ValueError("unexpected kit path")
            source = name.relative_to("continuous-memory")
            if source!=Path("memory") and not (source.parent==Path("llm-fundamentals/dev")
                                                 and source.suffix==".py"):
                continue
            data = bundle.read(info)
            if (pickup_live.CLI.parent/source).read_bytes()!=data:
                raise ValueError(f"archive code differs from checkout: {source}")
            target = path/source
            target.parent.mkdir(exist_ok=True,parents=True)
            with target.open("xb") as f:
                f.write(data)
            if source==Path("memory"):
                assert (info.external_attr>>16)&0o111
                target.chmod(0o755)
    return path/"memory"


def check(out,model,pages):
    if not __debug__:
        raise ValueError("enable assertions for verification")
    # The launcher picks python3 on PATH when no packaged venv exists.
    os.environ.update(PYTHONPATH="",PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"],
                      HF_HUB_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        app = extract(pages/"continuous-memory.zip",scratch/"continuous-memory")
        # Child processes have only the packaged files and installed dependencies.
        old = Path.cwd()
        cli = pickup_live.CLI
        try:
            os.chdir(scratch)
            pickup_live.CLI = app
            raw = subprocess.check_output([app,"--demo","--reader","--model",model,"--json"])
            demo = json.loads(raw)
            assert demo["reader"] and demo["restored"] and demo["missing"]["context"]["status"]=="clarify"
            for key,facts in [("before",[1,2]),("after",[1,6])]:
                r = demo[key]
                assert r["answer"]=="Lily" and r["context"]["sources"]==facts
                assert r["context"]["draft"]["verified"] is False
            saved = out/"demo-reader-final.json"
            if saved.exists():
                assert json.loads(saved.read_bytes())==demo
            print("Frozen reader demo verified",flush=True)
            for name in ("pilot","run"):
                work = scratch/name
                work.mkdir()
                root = out/name
                elapsed = pickup_live.run(root,model,work)
                checks,_ = pickup_live.check(root,work)
                saved = root/"live"
                assert json.loads(json.dumps(checks))==json.loads((saved/"checked.json").read_text())
                measured = digest(work/"live.jsonl")
                assert measured==digest(saved/"live.jsonl")
                print("Reproduced",name,measured,round(elapsed,2),"seconds",flush=True)
        finally:
            os.chdir(old)
            pickup_live.CLI = cli


if __name__=="__main__":
    check(*(Path(arg).resolve() for arg in sys.argv[1:]))
