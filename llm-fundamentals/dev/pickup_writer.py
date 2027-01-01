"""F610 deployment check. Append and summarize actual observations through ./memory.

No scoring labels or answers go into the notebook. The unit of work is a
single command. The caller alternates observation and maintenance time.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

from memory_fetch import digest
from reading_panel import NAMES

CLI = Path(__file__).resolve().parents[2]/"memory"
BLOCK = 256
BATCH = 32


def rows(file):
    with file.open() as stream:
        return [json.loads(s) for s in stream]


def fingerprint(value):
    return sha256(value.encode()).hexdigest()


def write(folder,key,data):
    with (folder/f"{key}.json").open("x") as out:
        print(json.dumps(data,indent=2,allow_nan=False),file=out)


class Stream:
    def __init__(self,path,model,log):
        self.args = [str(CLI),path,"stream","--model",model]
        self.counts = Counter()
        self.cost = Counter()
        self.log = log
        self.process = None
        self.starts = 0

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            self.process.stdout.close()
            assert self.process.wait(timeout=90)==0
            self.process = None

    def __call__(self,*args,expected_error=None):
        start = time.monotonic()
        if self.process is None:
            self.starts += 1
            self.line = 0
            self.process = subprocess.Popen(self.args,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.line += 1
        name = args[0] if not expected_error else "expected_error"
        cmd = json.dumps(list(map(str,args)))
        print(cmd,file=self.process.stdin,flush=True)
        reply = self.process.stdout.readline()
        elapsed = time.monotonic()-start
        assert reply,(self.starts,self.line,name)
        record = json.loads(reply)
        assert record["line"]==self.line
        self.cost[name] += elapsed
        self.counts[name] += 1
        print(json.dumps(dict(p=self.starts,line=self.line,action=name,seconds=elapsed,
                              command=fingerprint(cmd),reply=fingerprint(reply))),file=self.log)
        if expected_error is not None:
            assert not record["ok"] and expected_error in record["error"],record
            return
        assert record["ok"],(name,record)
        return record["result"]


@contextmanager
def live(path,model,output):
    init = subprocess.check_output([str(CLI),path,"--json","init","--ignore",*NAMES],text=True)
    assert json.loads(init)["at"]==0
    with (output/"commands.jsonl").open("x") as log:
        s = Stream(path,model,log)
        try:
            yield s
        finally:
            s.close()


def join(path,original,limit,output):
    """Compare rows in index order, including any extras. Count both note views."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"reference.db"
        shutil.copyfile(original,target)
        assert digest(original)==digest(target)
        db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
        ref = sqlite3.connect(target.resolve().as_uri()+"?mode=ro",uri=True)
        counts = {}
        try:
            assert db.execute("PRAGMA quick_check").fetchall()==[("ok",)]
            assert db.execute("PRAGMA foreign_key_check").fetchall()==[]
            for table,order in (("configuration","version"),("facts","stamp"),("events","stamp"),
                                ("postings","term,stamp"),("pairs","term,stamp")):
                prefix = "" if table in ("configuration","facts") else f" WHERE stamp <= {limit}"
                actual = db.execute(f"SELECT * FROM {table} ORDER BY {order}")
                expected = ref.execute(f"SELECT * FROM {table}{prefix} ORDER BY {order}")
                n = 0
                while True:
                    chunk = actual.fetchmany(8192)
                    assert chunk==expected.fetchmany(8192),(table,n)
                    if not chunk:
                        break
                    n += len(chunk)
                counts[table] = n
            assert db.execute("SELECT * FROM pair_state").fetchall()==[(1,limit)]
            counts.update(natural_differences=0,masked_differences=0,different_passages=0)
            sql = "SELECT writer,stamp,source,content,masked FROM notes "
            original = ref.execute(sql+"WHERE stamp<=? ORDER BY writer,stamp",(limit,))
            observed = db.execute(sql+"ORDER BY writer,stamp")
            docs = db.execute("SELECT body FROM events ORDER BY stamp")
            n = 0
            with (output/"changed.jsonl").open("x") as diffs:
                for n,(a,b,(text,)) in enumerate(zip(observed,original,docs,strict=True),1):
                    assert a[:3]==b[:3] and a[1]==n and a[2]==fingerprint(text)
                    if a!=b:
                        counts["natural_differences"] += int(a[3]!=b[3])
                        counts["masked_differences"] += int(a[4]!=b[4])
                        counts["different_passages"] += 1
                        print(json.dumps(dict(passage=n,live=a[3:],reference=b[3:])),file=diffs)
            assert n==limit
            counts["notes"] = n
            return counts
        finally:
            db.close()
            ref.close()


def projection(start,processed,target,previous=0.):
    elapsed = time.monotonic()-start
    rate = max(previous,elapsed/processed)
    seconds = 600+1.25*rate*(target-processed)
    return dict(seconds=elapsed,passages=processed,seconds_per_passage=rate,remaining=seconds,
                allowed=remaining()>=seconds)


def remaining():
    # Only restrict a live campaign. Reproduction on a later day has no historical deadline.
    import os
    deadline = os.getenv("PICKUP_WRITER_UNTIL")
    return float("inf") if not deadline else float(deadline)-time.time()


def run(root,model,folder,db,rate,*,prefix=False):
    start = time.monotonic()
    docs = rows(root/"docs.jsonl")
    visits = rows(root/"visits.jsonl")
    first = rows(root/"queries.jsonl")[0]
    total = len(docs)
    boundary = total//4
    assert total in (2048,65536) and len(visits)==32
    target = total
    ready = added = fact_count = probes = 0
    indexed = False
    turns = []
    def stamp(n):
        return n+16+16*(n>boundary) if n else 0

    def check():
        data = s("status")
        assert data["at"]==added+fact_count and data["passage_count"]==added
        assert data["fact_count"]==fact_count
        assert data["paired"]==(added if indexed else None)
        if ready:
            w, = data["writers"]
            assert (w["ready"],w["through"],w["remaining"])==(ready,stamp(ready),added-ready)
        else:
            assert not data["writers"]
        return data

    def batch():
        nonlocal ready
        r = s("summarize","--limit",BATCH)
        assert r["at"]==added+fact_count and r["added_notes"]==min(BATCH,added-ready)
        ready += r["added_notes"]
        assert r["through"]==stamp(ready) and r["remaining"]==added-ready
        return r

    def restart():
        old = check()
        original = s("open",stamp(ready))
        assert original["passages"][0]["body"]==docs[ready-1]["body"]
        note = s("open",stamp(ready),"--note")
        s.close()
        assert old==check()
        assert original==s("open",stamp(ready))
        assert note==s("open",stamp(ready),"--note")
        s("open",added+fact_count+1,expected_error="outside visible history")

    def facts(records):
        nonlocal fact_count
        for r in records:
            assert s("fact",r["name"],"city",r["city"])==dict(added=r["time"])
            fact_count += 1
        for r in visits[:fact_count]:
            cut = boundary+16 if r["time"]<=16 else boundary+32
            # An initial visit can be checked before any passage has arrived.
            cut = min(cut,added+fact_count)
            x = s("lookup",r["name"],"city","--at",cut)
            assert x==dict(at=cut,fact=dict(stamp=r["time"],subject=r["name"],field="city",value=r["city"]))

    def request():
        opts = ["--mode","book","--label",first["label"],"--rank","note","--reopen",4,
                "--names",*first["pair"],"--follow","city","--at",boundary+16]
        r = s("resume",first["cue"],*opts)
        assert r["at"]==boundary+16
        if r["answer"] is not None:
            v, = [v for v in visits[:16] if v["name"]==r["answer"]]
            assert r["follow"]["fact"]==dict(stamp=v["time"],subject=v["name"],field="city",value=v["city"])
        else:
            assert r["follow"]["status"]=="skipped" and r["follow"]["fact"] is None
        return r

    def pending(doc):
        nonlocal probes
        excerpt = " ".join(doc["body"].split()[:96])
        cmd = ("resume",excerpt,"--mode","book","--label",doc["label"],"-k",4)
        wanted = ("--rank","note","--reopen",2)
        s(*cmd,*wanted,expected_error="run summarize first")
        out = s(*cmd,*wanted,"--pending","source")
        assert out.pop("fallback")=="pending-notes"
        assert out==s(*cmd,"--rank","source")
        assert added+fact_count in {r["stamp"] for r in out["trace"]["hits"]}
        probes += 1

    with live(db,model,folder) as s:
        facts(visits[:16])
        check()
        while added<target:
            if added==boundary:
                earlier = request()
                restart()
                assert earlier==request()
                facts(visits[16:])
                assert earlier==request()
                if total==65536:
                    estimate = projection(start,added,total,rate)
                    write(folder,"forecast",estimate)
                    print("first window",estimate,flush=True)
                    if prefix or not estimate["allowed"]:
                        target = added+BLOCK
            if added==target-BLOCK:
                index = s("index")
                assert index["indexed"]==added+fact_count
                indexed = True
                check()
            for j in range(BLOCK):
                doc = docs[added]
                added += 1
                assert s("add","--label",doc["label"],"--",doc["body"])==dict(added=stamp(added))
                if j==0:
                    pending(doc)
                # Leave a small backlog so newer passages can arrive.
                if (j+1)%BATCH==0 and j+1>BATCH:
                    batch()
                if added==2*BATCH:
                    assert ready==BATCH
                    restart()
            batch()
            assert ready==added
            check()
            turns.append(dict(through=added,elapsed=time.monotonic()-start))
            s.log.flush()
            print(added,"elapsed",round(turns[-1]["elapsed"],2),"s",flush=True)
        before = s("open",stamp(ready),"--note")
        assert batch()["added_notes"]==0
        assert before==s("open",stamp(ready),"--note")
        restart()
        assert earlier==request()
        check()
        assert s.counts["add"]==target and s.counts["fact"]==32 and probes==target//BLOCK
    appended = time.monotonic()-start
    print("checking stored rows",flush=True)
    counts = join(db,root/"notebook.db",target,folder)
    measured = dict(checks=counts,goal=total,commands=dict(s.counts),seconds=dict(s.cost),blocks=turns,
                    pending_checks=probes,starts=s.starts,append_seconds=appended,
                    total_seconds=time.monotonic()-start,rate=appended/target)
    print(counts,"commands",s.counts,"seconds",measured["total_seconds"],flush=True)
    write(folder,"checked",measured)


def main(split,out,model):
    prefix = split=="prefix"
    if prefix:
        split = "run"
    if not __debug__ or split not in ("pilot","run"):
        raise ValueError("use assertions and a valid split")
    out = Path(out)
    root = out/split
    folder = root/"writer"
    folder.mkdir()
    rate = 0
    if split=="run":
        pilot = json.loads((out/"pilot/writer/checked.json").read_text())
        assert pilot["checks"]["notes"]==2048 and pilot["pending_checks"]==8
        rate = pilot["rate"]
        cost = 600+1.25*rate*(16384+BLOCK)
        print("cost to first window and updates",cost,"s",flush=True)
        if cost>remaining():
            raise RuntimeError("insufficient time for writer replay")
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp)/"incremental.db"
        try:
            run(root,model,folder,db,rate,prefix=prefix)
        finally:
            if db.exists():
                shutil.copyfile(db,folder/db.name)
                assert digest(db)==digest(folder/db.name)
                print("local copy verified",db.stat().st_size,digest(db),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
