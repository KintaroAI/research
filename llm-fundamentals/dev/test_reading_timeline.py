"""Notebook contract across restarts, inactive projects, missing facts and damaged responses."""
import json
from pathlib import Path
import random
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from reading_book import append
from reading_clues import through
from reading_index import Library
from reading_timeline import Notebook


def writer(texts, _):
    return [(t, "short " + t) for t in texts]


class ClockTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"my notebook.db"
        with Library(self.path,create=True,ignored=("Lily","Lucy")) as db:
            self.assertEqual(append(db,"An earlier note about rest."),1)

    def test_combined_pages_and_lost_receipts(self):
        with Library(self.path) as db, Library(self.path) as peer:
            b = Notebook(db)
            other = Notebook(peer)
            self.assertEqual(b.timeline(at=0),dict(at=0,next_at=None,timeline=[]))
            b.index()
            self.assertEqual(b.append("Raised a sail.","boat",if_at=1),2)
            self.assertEqual(other.record("Ben","city","London",if_at=2),3)
            b.summarize("v",writer)
            self.assertEqual(other.append("A map of the dock.",if_at=3),4)
            self.assertEqual(b.record("Ben","city","Oslo",if_at=4),5)
            before = b.status()
            for stale in (0,1,2,3,4,6,-1,True):
                with self.assertRaises(ValueError):
                    b.append("extra",if_at=stale)
                with self.assertRaises(ValueError):
                    other.record("Ben","city","Oslo",if_at=stale)
            self.assertEqual(other.status(),before)
            self.assertEqual(through(db),3)
            tail = b.timeline(k=2)
            head = other.timeline(k=3,at=tail["next_at"])
            self.assertIsNone(head["next_at"])
            items = head["timeline"]+tail["timeline"]
            self.assertEqual(items,b.timeline()["timeline"])
            self.assertEqual([x["stamp"] for x in items],list(range(1,6)))
            self.assertEqual([x["kind"] for x in items],["passage","passage","fact","passage","fact"])
            self.assertEqual([items[i]["value"] for i in (2,4)],["London","Oslo"])
            for k in (0,33):
                with self.assertRaises(ValueError):
                    b.timeline(k=k)
            with self.assertRaises(ValueError):
                b.timeline(at=6)

    def test_conditional_competing_appends(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        gate = Barrier(2,timeout=10)
        def send(fact):
            with Library(self.path) as store:
                b = Notebook(store)
                gate.wait()
                try:
                    if fact:
                        return b.record("Tom","city","Oslo",if_at=1)
                    return b.append("Lost a key.",if_at=1)
                except ValueError as e:
                    self.assertIn("found #2",str(e))
                    return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(list(pool.map(send,[False,True])),[2,None])
        with Library(self.path,readonly=True) as store:
            self.assertEqual(Notebook(store).clock,2)

    def test_recover_one_committed_and_one_unfinished_transaction(self):
        import sys
        from reading_integrity import verify
        # Exit only this disposable child, without closing its SQLite connection.
        # The first commit lost its reply. The next write spills dirty pages.
        child = """
import os,sys
from reading_book import append
from reading_index import Library
from reading_timeline import Notebook
db = Library(sys.argv[1])
b = Notebook(db)
b.index()
b.record('Iris','city','Rome',if_at=1)
db.db.execute('PRAGMA cache_size=4')
with db.batch():
    for i in range(12):
        append(db,'the dock lights bridge fishing boats blankets maps old brass key '*80)
    os._exit(17)
"""
        run = subprocess.run([sys.executable,"-B","-c",child,self.path],
                             cwd=Path(__file__).resolve().parent,capture_output=True)
        self.assertEqual(run.returncode,17,run.stderr)
        with Library(self.path) as db:
            b = Notebook(db)
            self.assertEqual(verify(db)["at"],2)
            with self.assertRaisesRegex(ValueError,"found #2"):
                b.record("Iris","city","Rome",if_at=1)
            self.assertEqual(b.lookup("Iris","city")["value"],"Rome")
            self.assertFalse(b.search("boats")["hits"])
            self.assertEqual(b.append("Try again.",if_at=2),3)
            self.assertEqual(verify(db)["paired"],2)

    def test_timeline_stream_after_rejection(self):
        cli = Path(__file__).resolve().parents[2]/"memory"
        requests = [["fact","Iris","city","Boston","--if-at","1"],
                    ["add","ticket","--if-at","1"],["timeline","-k","1"],
                    ["add","ticket","--if-at","2"],["timeline","--at","1"]]
        proc = subprocess.run([cli,self.path,"stream"],check=True,text=True,capture_output=True,
                              input="".join(json.dumps(r)+"\n" for r in requests))
        result = list(map(json.loads,proc.stdout.splitlines()))
        self.assertEqual([r["ok"] for r in result],[True,False,True,True,True])
        self.assertIn("found #2",result[1]["error"])
        self.assertEqual(result[2]["result"]["timeline"][0]["value"],"Boston")
        self.assertEqual(result[3]["result"]["added"],3)
        self.assertEqual(result[4]["result"]["timeline"][0]["stamp"],1)
        view = subprocess.check_output([cli,self.path,"timeline","-k","2"],text=True)
        self.assertIn("#2 Iris",view)
        self.assertIn('#3 "" · ticket',view)
        self.assertIn("--at 1",view)

    def test_history(self):
        with Library(self.path) as db:
            book = Notebook(db)
            before = book.search("earlier note")
            book.index()
            times = [
                book.record("Lily","city","Rome"),
                book.record("Lily","city","Rome"),
                book.append("Lily broke the school bell.","school"),
                book.record("Lily","city","Boston"),
                book.record("Lucy","city","Boston"),
                book.record("Lily","works","bakery"),
                book.append("Lucy carried a little bell.","school"),
                book.record("Lily","city","Paris"),
            ]
            self.assertEqual(times,list(range(2,10)))
            self.assertEqual(through(db),3)
            self.assertEqual(book.summarize("v1",writer,at=7),dict(writer="v1",at=7,added_notes=2))
            self.assertEqual(book.summarize("v1",writer),dict(writer="v1",at=9,added_notes=1))
            self.assertEqual(book.open(8,note=True)["passages"][0]["stamp"],8)
            self.assertEqual(book.open(2)["fact"]["value"],"Rome")
            self.assertEqual(book.open(4,at=7,note=True)["passages"][0]["body"],"Lily broke the school bell.")
            for args in (dict(stamp=2,note=True),dict(stamp=8,at=7),dict(stamp=7,at=6)):
                with self.assertRaises(ValueError):
                    book.open(**args)
        with Library(self.path,readonly=True) as db:
            book = Notebook(db)
            self.assertEqual(book.search("earlier note",at=1),before)
            self.assertFalse(book.search("Paris bakery Boston")["hits"])
            self.assertEqual(book.lookup("Lily","city",at=3)["stamp"],3)
            self.assertIsNone(book.lookup("Lily","city",at=1))
            self.assertEqual(book.open(3)["fact"],book.lookup("Lily","city",at=4))
            self.assertEqual(book.recent(at=7)["passages"][0]["stamp"],4)
            self.assertEqual(book.search("bell",at=8)["candidates"],[4,8])
            self.assertEqual(book.resume("school bell",at=7)["trace"]["candidates"],[4])
            self.assertEqual(book.resume("bell",mode="spaced")["trace"]["candidates"],[4,8])
            self.assertEqual(book.resume("bell",mode="book",label="school")["trace"]["candidates"],[8,4])
            with self.assertRaises(ValueError):
                book.lookup("Lily","city",at=10)

    def test_against_list_at_every_cut(self):
        rng = random.Random(101)
        with Library(self.path) as db:
            b = Notebook(db)
            # This disposable, single-process list check does not measure disk durability.
            db.db.execute("PRAGMA synchronous=OFF")
            events = [None]
            for _ in range(500):
                if rng.random() < .3:
                    self.assertEqual(b.append("train platform"),len(events)+1)
                    events.append(None)
                else:
                    key = rng.choice(["a","b","c"])
                    self.assertEqual(b.record(key,"line","7"),len(events)+1)
                    events.append(key)
            for at in range(len(events)+1):
                records = list(enumerate(events[:at],1))
                for key in ("a","b","c"):
                    last = next((i for i,x in reversed(records) if x==key),None)
                    fact = b.lookup(key,"line",at=at)
                    self.assertEqual(fact["stamp"] if fact else None,last)
                self.assertEqual([x["stamp"] for x in b.recent(at=at)["passages"]],
                                 [i for i,key in reversed(records) if not key][:4])
                if at:
                    r = b.open(at)
                    self.assertEqual(r.get("fact",{}).get("subject"),events[at-1])
                    if events[at-1] is None:
                        self.assertEqual(r["passages"][0]["stamp"],at)

    def test_reopen(self):
        with Library(self.path) as db:
            b = Notebook(db)
            for i in range(6):
                b.append(f"A boat at dock {i}","reading")
                b.record("dock","number",str(i))
            b.summarize("v1",writer)
            calls = []
            def score(texts,cue,mask,ignore):
                self.assertEqual(ignore,db.ignored)
                calls.append(texts)
                if len(calls)==1:
                    self.assertFalse(mask)
                    self.assertTrue(all(t.startswith("short ") for t in texts))
                    return list(range(6,0,-1))
                self.assertEqual(mask,db.ignored)
                return [0]*len(texts)
            opts = dict(mode="book",label="reading",rank="note",reopen=4)
            result = b.resume("boat",score=score,**opts)
            self.assertEqual(list(map(len,calls)),[6,4])
            self.assertEqual([r["stamp"] for r in result["ranking"]],[2,4,6,8,10,12])
            self.assertEqual([r["stamp"] for r in result["reopened"]],[8,6,4,2])
            self.assertEqual(result["passages"][0]["stamp"],8)
            with self.assertRaises(ValueError):
                b.resume("boat",score=lambda texts,*a:[0 if len(texts)==6 else float("nan")]*len(texts),**opts)
            for args in (dict(mode="book"),dict(rank="source",reopen=1),dict(reopen=4),dict(follow="city")):
                with self.assertRaises(ValueError):
                    b.resume("boat",**args)
            b.append("Boat","reading")
            with self.assertRaises(ValueError):
                b.resume("boat",score=score,**opts)

    def test_follow_only_with_evidence(self):
        with Library(self.path) as db:
            b = Notebook(db)
            b.append("Lily explored the broken bridge.","story")
            b.record("Lily","city","Paris")
            b.record("Lucy","city","Paris")
            b.record("Lily","city","Boston")
            args = dict(follow="city",names=("Lily","Lucy"))
            def try_name(*answers,at=None):
                return b.resume("broken bridge",at=at,choose=lambda *a:answers,**args)
            self.assertEqual(try_name("Lily","Lily")["follow"]["fact"]["stamp"],5)
            self.assertEqual(try_name("Lily","Lily",at=4)["follow"]["fact"]["stamp"],3)
            self.assertEqual(try_name("Lily","Lily",at=2)["follow"]["status"],"missing")
            with patch.object(b,"lookup",side_effect=AssertionError("no name approved")):
                for proposal in (("Lucy","Lucy"),("Lily","Lucy"),(None,None)):
                    self.assertEqual(try_name(*proposal)["follow"]["status"],"skipped")
            self.assertEqual(b.clock,5)

    def test_rollback(self):
        with Library(self.path) as db:
            b = Notebook(db)
            b.record("s","f","x")
            db.db.execute("""CREATE TRIGGER stop BEFORE INSERT ON facts BEGIN SELECT RAISE(FAIL,'stop'); END""")
            with self.assertRaises(sqlite3.IntegrityError):
                b.record("s","f","bad")
            self.assertEqual(b.clock,2)
            self.assertEqual(b.lookup("s","f")["value"],"x")
            for s in ("", "  ", "a\0b"):
                with self.assertRaises(ValueError):
                    b.record("s","f",s)
            self.assertEqual(b.append("go"),3)

    def test_stream(self):
        tool = Path(__file__).resolve().parents[2]/"memory"
        commands = [["fact","Lily","city","Dallas"],["add","Lily went sailing.","--label","book"],
                    ["add","-"],[],["bad"],["init"],["lookup","Lily","city","--at","2"],
                    ["resume","sailing","--mode","book","--label","book"],["open","2","--note"],
                    ["fact","Lily","city","Boston"],["open","2"],["open","3"],
                    ["add","refuse abbreviated option","--la","example"],["add","hi","\ud800"],
                    ["resume","absent","--names","Lucy","Lucy"]]
        rows = [json.dumps(row) for row in commands] + ["not JSON", '["recent"]']
        p = subprocess.run([tool,self.path,"stream"],input="\n".join(rows),text=True,
                          capture_output=True,check=True,cwd=self.path.parent)
        out = list(map(json.loads,p.stdout.splitlines()))
        self.assertEqual([r["line"] for r in out],list(range(1,len(rows)+1)))
        self.assertEqual([i for i,r in enumerate(out) if not r["ok"]],[2,3,4,5,8,12,13,14,15])
        self.assertEqual(out[6]["result"]["fact"]["stamp"],2)
        self.assertEqual(out[7]["result"]["passages"][0]["stamp"],3)
        self.assertEqual(out[10]["result"]["fact"]["value"],"Dallas")
        self.assertEqual(out[-1]["result"]["at"],4)
        with Library(self.path,readonly=True) as db:
            self.assertEqual(Notebook(db).lookup("Lily","city")["value"],"Boston")

    def test_idle_budget(self):
        with Library(self.path) as db:
            b = Notebook(db)
            self.assertEqual(b.status(),dict(at=1,passage_count=1,fact_count=0,paired=None,writers=[]))
            b.record("s","f","x")
            b.append("Second passage")
            b.record("s","f","y")
            b.record("s","f","z")
            b.append("Third passage")
            b.index()
            self.assertEqual(b.summarize("writer",writer,limit=2),
                             dict(writer="writer",at=6,added_notes=2,remaining=1,through=3))
            self.assertEqual(b.status()["writers"][0]["remaining"],1)
            self.assertEqual(b.status(at=2)["writers"][0]["through"],1)
            self.assertEqual(b.status(at=2)["paired"],1)
            self.assertEqual(b.summarize("writer",writer,limit=1)["through"],6)
            self.assertEqual(b.summarize("writer",writer,limit=2,at=4)["added_notes"],0)
            self.assertEqual(b.summarize("second",writer,limit=1)["remaining"],2)
            self.assertEqual(b.status(at=0)["writers"],[])
            for bad in (False,0,-1):
                with self.assertRaises(ValueError):
                    b.summarize("wrong",writer,limit=bad)
        with Library(self.path,readonly=True) as db:
            st = Notebook(db).status()
            self.assertEqual([r["ready"] for r in st["writers"]],[1,3])
            self.assertEqual(st["fact_count"],3)

    def test_busy_stream(self):
        tool = Path(__file__).resolve().parents[2]/"memory"
        commands = [["status"],["fact","Iris","city","Vienna"],["add","Iris found the key.","--label","home"],
                    ["status","--at","2"],["status"],["resume","banana","--mode","book","--label","home",
                    "--question","Where?","--names","Iris","Sam","--follow","city","--draft"],
                    ["summarize","--limit","0"],["status"]]
        p = subprocess.run([tool,self.path,"stream","--model",self.path.parent/"absent"],
                           input="".join(json.dumps(c)+"\n" for c in commands),
                           text=True,capture_output=True,check=True)
        rows = list(map(json.loads,p.stdout.splitlines()))
        self.assertEqual([i for i,r in enumerate(rows) if not r["ok"]],[6])
        self.assertEqual(rows[0]["result"]["at"],1)
        self.assertEqual(rows[3]["result"]["passage_count"],1)
        self.assertEqual(rows[4]["result"]["passage_count"],2)
        self.assertEqual(rows[4]["result"],rows[-1]["result"])
        self.assertEqual(rows[5]["result"]["context"]["status"],"clarify")
        self.assertEqual(rows[5]["result"]["reason"],"no-overlap")

    def test_activity_pages_across_facts(self):
        with Library(self.path) as db:
            b = Notebook(db)
            self.assertEqual(b.activities(at=0),dict(at=0,scanned=0,activities=[],next_at=None))
            self.assertEqual(b.history("Iris","city")["history"],[])
            b.record("Iris","city","Boston")
            b.append("The box arrived.","launch")
            b.record("Iris","city","Chicago")
            b.record("Sam","city","London")
            with db.batch():
                for i in range(256):
                    db.append("Work on item "+str(i),"launch" if i%2 else "planning")
            b.record("Iris","city","Chicago")
            status = b.activities()
            self.assertEqual(status,dict(at=262,scanned=256,next_at=3,activities=[
               dict(last=261,label="launch",count=128),dict(last=260,label="planning",count=128)]))
            self.assertEqual(b.activities(at=3),dict(at=3,scanned=2,next_at=None,activities=[
               dict(last=3,label="launch",count=1),dict(last=1,label="",count=1)]))
            latest = b.history("Iris","city",k=2)
            self.assertEqual([r["stamp"] for r in latest["history"]],[262,4])
            self.assertEqual(latest["next_at"],3)
            old = b.history("Iris","city",at=latest["next_at"])
            self.assertEqual(old["history"],[b.lookup("Iris","city",at=3)])
            self.assertIsNone(old["next_at"])
            self.assertEqual(b.history("Iris","city",at=1)["history"],[])
            with self.assertRaises(ValueError):
                b.history("Iris","city",k=33)
            with self.assertRaises(ValueError):
                b.activities(at=263)

    def test_history_cli(self):
        tool = Path(__file__).resolve().parents[2]/"memory"
        commands = [["fact","Iris","city","Boston"],["add","A red journal.","--label","reading"],
                    ["fact","Iris","city","Toronto"],["history","Iris","city","-k","1"],
                    ["activities","--at","2"],["activities"]]
        p = subprocess.run([tool,self.path,"stream"],input="".join(json.dumps(c)+"\n" for c in commands),
                           text=True,capture_output=True,check=True)
        rows = [json.loads(line)["result"] for line in p.stdout.splitlines()]
        self.assertEqual(rows[3]["history"][0]["value"],"Toronto")
        self.assertEqual(rows[3]["next_at"],3)
        self.assertEqual(rows[4]["activities"],[dict(label="",last=1,count=1)])
        self.assertEqual(rows[5]["activities"][0]["label"],"reading")
        proc = subprocess.run([tool,self.path,"--json","verify"],text=True,capture_output=True,check=True)
        self.assertTrue(json.loads(proc.stdout)["verified"])

    def test_recall_query_plans(self):
        """Hot paths must avoid scanning the history or sorting an unbounded list."""
        with Library(self.path) as db:
            book = Notebook(db)
            book.record("Iris","city","Vienna")
            with db.batch():
                for i in range(270):
                    db.append("Iris bought a red journal.","reading")
            book.record("Iris","city","Boston")
            book.index()
            book.summarize("test",writer)
            statements = set()
            db.db.set_trace_callback(statements.add)
            book.status()
            book.history("Iris","city",at=230)
            book.lookup("Iris","city")
            book.activities()
            book.resume("red journal",mode="book",label="reading",rank="note",reopen=4,
                        score=lambda c,*args:list(range(len(c))))
            book.resume("red journal",mode="pairs")
            db.db.set_trace_callback(None)
            self.assertTrue(statements)
            for sql in statements:
                plan = [r[3] for r in db.db.execute("EXPLAIN QUERY PLAN "+sql)]
                for detail in plan:
                    self.assertNotIn("TEMP B-TREE",detail)
                    if "SCAN " not in detail or "sqlite_master" in detail or "CONSTANT ROW" in detail:
                        continue
                    # A backward cursor starting at the last record is a SCAN
                    # in SQLite's explanation, even with a one-record limit.
                    self.assertEqual(sql,"SELECT stamp FROM events ORDER BY stamp DESC LIMIT 1")
                    codes = [r[1] for r in db.db.execute("EXPLAIN "+sql)]
                    self.assertIn("Last",codes)

    def test_whole_batches_are_independent_of_clock_and_budget(self):
        with Library(self.path) as db:
            book = Notebook(db)
            with db.batch():
                for i in range(1,32):
                    db.append("Passage "+str(i))
            book.record("Lily","city","Dallas")
            with db.batch():
                for i in range(32,97):
                    db.append("Passage "+str(i))
            calls = []
            def generate(texts,ignored):
                calls.append(texts)
                return writer(texts,ignored)
            def schedule(at,cap=None):
                r = book.summarize("fixed",generate,at=at,limit=cap,whole_batches=True)
                return (r["added_notes"],r["through"],r["remaining"])
            self.assertEqual(schedule(31),(0,0,31))
            self.assertEqual(schedule(32),(32,32,0))
            self.assertEqual(schedule(33),(0,32,0))
            self.assertEqual(schedule(97,31),(0,32,64))
            self.assertEqual(schedule(98,55),(32,65,33))
            self.assertEqual(schedule(25),(0,25,0))
            self.assertEqual(schedule(98),(32,97,1))
            self.assertEqual(book.status()["writers"][0]["remaining"],1)
            self.assertEqual(calls,[[db.read(i+j)["body"] for j in range(32)] for i in (1,33,65)])
            book.summarize("unmatched",writer,limit=3)
            with self.assertRaisesRegex(ValueError,"partial batch"):
                book.summarize("unmatched",generate,whole_batches=True)
            self.assertEqual(len(calls),3)
