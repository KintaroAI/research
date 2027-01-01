import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from reading_book import append,enable,resume,summarize,saved
from reading_clues import through
from reading_index import Library


def brief(texts,ignored):
    return [(t.split(".")[0],"masked "+t.split(".")[0]) for t in texts]


class NotebookTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder=Path(temp.name)
        self.path=self.folder/"notebook.db"
        with Library(self.path,create=True) as db:
            append(db,"Lily found a bell. A green bell.","book")
            append(db,"Buy pears at the market.","chores")
            append(db,"Lucy rang the school bell.","book")

    def test_summary_waits_for_append_without_rereading_or_regenerating(self):
        with Library(self.path) as db, Library(self.path) as appender:
            def timeout():
                return db.db.execute("PRAGMA busy_timeout").fetchone()[0]
            old = timeout()
            calls = []
            def delayed(texts,ignored):
                self.assertFalse(db.db.in_transaction)
                calls.append(list(texts))
                appender.db.execute("BEGIN IMMEDIATE")
                appender.append("One more passage.")
                return brief(texts,ignored)
            with patch("reading_book.time.sleep",side_effect=lambda _:appender.db.commit()) as gap:
                result=summarize(db,"test",delayed)
            gap.assert_called_once()
            self.assertEqual(timeout(),old)
            self.assertEqual(len(calls),1)
            self.assertEqual((result["at"],result["added_notes"],db.clock),(3,3,4))
            self.assertEqual(summarize(db,"test",brief)["added_notes"],1)

    def test_summary_does_not_swallow_a_timeout_or_retry_an_insert(self):
        with Library(self.path) as db, Library(self.path) as other:
            db.db.execute("PRAGMA busy_timeout=0")
            with other.batch(), self.assertRaises(sqlite3.OperationalError):
                summarize(db,"test",brief)
            self.assertEqual(db.db.execute("PRAGMA busy_timeout").fetchone()[0],0)
            def failed(texts,ignored):
                yield ("first","first")
                raise sqlite3.OperationalError("failed after first row")
            with self.assertRaisesRegex(sqlite3.OperationalError,"failed after"):
                summarize(db,"test",failed)
            self.assertFalse(db.db.in_transaction)
            self.assertEqual(summarize(db,"test",brief)["added_notes"],3)

    def test_revisions(self):
        with Library(self.path) as db:
            def unexpected(*args):
                raise AssertionError("writer should not process an existing row")
            with self.assertRaises(ValueError):
                saved(db,1)
            self.assertEqual(summarize(db,"v1",brief,at=2)["added_notes"],2)
            before=saved(db,1)
            self.assertEqual(summarize(db,"v1",brief)["added_notes"],1)
            self.assertEqual(summarize(db,"v1",unexpected)["added_notes"],0)
            self.assertEqual(summarize(db,"v2",brief)["added_notes"],3)
            with self.assertRaises(ValueError):
                saved(db,1)
            self.assertEqual(saved(db,1,writer="v1"),before)
            with self.assertRaises(ValueError):
                saved(db,2,writer="v2",at=1)
            with self.assertRaises(ValueError):
                summarize(db,"bad",lambda a,b:[])
            with self.assertRaises(ValueError):
                saved(db,1,writer="bad")
            db.db.execute("UPDATE events SET body='altered' WHERE stamp=1")
            with self.assertRaises(ValueError):
                saved(db,1,writer="v1")

    def test_context(self):
        with Library(self.path) as db:
            enable(db)
            summarize(db,"test",brief)
            def score(contexts,cue,mask,ignored):
                self.assertEqual(cue,"ringing a bell")
                self.assertEqual(len(contexts),2)
                self.assertTrue(all(c.startswith("masked ") for c in contexts))
                return [int("Lucy" in c) for c in contexts]
            def choose(text,cue,names):
                self.assertEqual(text,"Lily found a bell")
                self.assertEqual(names,["Lily","Lucy"])
                return ("Lily","Lily")
            args=dict(rank="note",read="note",names=["Lily","Lucy"],score=score,choose=choose)
            r=resume(db,"ringing a bell",**args)
            self.assertEqual((r["status"],r["answer"],r["passages"][0]["stamp"]),("answered","Lily",1))
            self.assertEqual(db.clock,3)
            for values,status in [(("Lily","Lucy"),"uncertain"),(("Lucy","Lucy"),"unsupported")]:
                self.assertEqual(resume(db,"ringing a bell",**dict(args,choose=lambda *a:values))["status"],status)
            self.assertEqual(resume(db,"qwerty",**args)["status"],"no-match")
            self.assertEqual(append(db,"Another bell."),4)
            self.assertEqual(through(db),4)
            self.assertEqual(resume(db,"ringing a bell",at=3,**args),r)

    def test_note_cannot_invent_evidence(self):
        with Library(self.path) as db:
            with self.assertRaises(ValueError):
                summarize(db,"writer",lambda texts,ignored:[(" ","bad") for _ in texts])
            summarize(db,"writer",lambda texts,ignored:[("Jane ran","test") for _ in texts])
            r=resume(db,"bell",read="note",names=["Lily","Jane"],choose=lambda *args:["Jane","Jane"])
            self.assertEqual(r["status"],"unsupported")
            self.assertFalse(r["in_source"])
            self.assertIsNone(r["answer"])
            with self.assertRaises(ValueError):
                resume(db,"bell",writer="arbitrary")
            r=resume(db,"bell",rank="note",score=lambda c,*args:[0]*len(c))
            self.assertEqual(r["writer"],"writer")
            with self.assertRaises(ValueError):
                resume(db,"bell",rank="note",score=lambda c,*args:[float("nan")]*len(c))

    def test_commands(self):
        command=Path(__file__).resolve().parents[2]/"memory"
        def call(*args):
            p=subprocess.run([command,self.path,"--json",*args],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            return json.loads(p.stdout)
        self.assertEqual(call("index")["indexed"],3)
        self.assertEqual(call("resume","bell")["trace"]["mode"],"pairs")
        self.assertEqual(call("add","bought pears")["added"],4)
        self.assertEqual(call("resume","bell","--at","2")["passages"][0]["stamp"],1)
        self.assertFalse(call("resume","bell","--label","chores")["passages"])
        with Library(self.path) as db:
            summarize(db,"test",brief)
        self.assertEqual(call("open","1","--note")["passages"][0]["body"],"Lily found a bell")
        self.assertEqual(call("resume","bell","--read","note","--at","2")["writer"],"test")
