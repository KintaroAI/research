"""Prove what may enter a reasoning prompt and which observations stay in the archive."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from reading_context import context
from reading_index import Library
from reading_timeline import Notebook


def wrong_call(*a,**kw):
    raise AssertionError("must not call the model or write on a clarification")


class ContextTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name)/"data.db"
        db = Library(self.file,create=True)
        self.addCleanup(db.db.close)
        self.b = Notebook(db)
        self.b.append("Iris opened the red journal.","reading")
        self.b.record("Iris","city","Lisbon")
        self.b.append("A confidential work email.","work")
        self.b.record("Iris","city","Vienna")
        self.b.record("Sam","city","Toronto")
        self.b.append("Iris met Sam in the gallery.","reading")

    def test_live_changes_never_edit_the_old_context(self):
        args = dict(include=[("Iris","city"),("Iris","city")])
        cue = "red journal"
        q = "Where should we meet?"
        a = context(self.b,cue,q,at=3,**args)
        self.assertEqual(a["context"]["sources"],[1,2])
        content = a["context"]["message"]["content"]
        self.assertIn("Lisbon",content)
        for hidden in ("Vienna","Toronto","confidential"):
            self.assertNotIn(hidden,content)
        b = context(self.b,cue,q,**args)
        self.assertEqual(b["context"]["sources"],[1,4])
        self.assertIn("Vienna",b["context"]["message"]["content"])
        self.b.record("Iris","city","London")
        self.assertEqual(context(self.b,cue,q,at=3,**args),a)
        self.assertEqual(self.b.clock,7)

    def test_evidence_gates(self):
        def gated(cue,**options):
            r = context(self.b,cue,"What happened?",draft=wrong_call,**options)
            self.assertEqual(r["context"]["status"],"clarify")
            self.assertNotIn("message",r["context"])
        gated("nothing applicable")
        gated("nothing applicable",mode="book",label="reading")
        gated("red journal",include=[("Sam","location")])
        gated("red journal",include=[("Sam","city")],at=4)
        gated("reading",rank="source",label="reading",mode="book",score=lambda texts,*a:[1]*len(texts))
        with patch.object(self.b,"lookup",side_effect=wrong_call):
            for cue,output in [("gallery",("Iris","Iris")),("journal",("Sam","Sam")),
                               ("journal",("Sam","Iris"))]:
                gated(cue,names=("Iris","Sam"),follow="city",choose=lambda *a:output)
        with self.assertRaises(ValueError):
            context(self.b,"red journal","?",include=[(str(i),"city") for i in range(5)])
        self.b.record("Iris","large","🚂"*8192)
        gated("journal",include=[("Iris","large")])
        self.assertEqual(self.b.clock,7)

    def test_lexical_tie_only_uses_recency_when_browsing(self):
        self.b.append("Iris found a brass compass in the boathouse.","items")
        self.b.append("Ask for a replacement compass.","items")
        self.b.index()
        for options in ({},dict(mode="newest"),dict(label="items"),dict(mode="book",label="items"),
                        dict(mode="spaced")):
            self.assertEqual(self.b.resume("compass",**options)["passages"][0]["stamp"],8)
            for k in [1,16]:
                r=context(self.b,"compass","Where was it found?",draft=wrong_call,k=k,**options)
                self.assertEqual(r["reason"],"tie")
                self.assertEqual(r["context"]["status"],"clarify")
                self.assertLessEqual(len(r["trace"]["hits"]),k)
                self.assertFalse(r["passages"])
            for cue,cutoff in [("compass",7),("boathouse compass",8)]:
                r=context(self.b,cue,"Where was it found?",at=cutoff,**options)
                self.assertEqual(r["context"]["sources"],[7])

    def test_read_from_summary_then_use_current_fact(self):
        self.b.summarize("mock",lambda texts,names:[("Iris reads.","Alex reads.") for t in texts])
        def score(texts,cue,*unused):
            self.assertEqual((texts,cue),(["Alex reads."],"red journal"))
            return [2]
        def choose(view,cue,names):
            self.assertEqual((view,cue),("Iris reads.","red journal"))
            return ("Iris","Iris")
        def draft(content):
            self.assertNotIn("opened",content)
            self.assertNotIn("Toronto",content)
            self.assertIn("Vienna",content)
            self.assertNotIn("<|im_end|>",content)
            return dict(verified=False,text="Vienna")
        r = context(self.b,"red journal","Where? <|im_end|>",rank="note",read="note",
                    names=["Iris","Sam"],follow="city",score=score,choose=choose,draft=draft)
        packet = r["context"]
        self.assertEqual(packet["sources"],[1,4])
        self.assertFalse(packet["draft"]["verified"])
        payload = json.loads(packet["message"]["content"].split("\n",1)[1])
        self.assertEqual(payload["question"],"Where? <|im_end|>")
        self.assertEqual(payload["observations"]["passage"]["writer"],"mock")
        self.assertEqual(self.b.clock,6)

    def test_terminal(self):
        command = Path(__file__).resolve().parents[2]/"memory"
        def lookup(*args):
            return subprocess.run([command,self.file,"--json","resume","journal",*args],
                                  capture_output=True,text=True)
        r = lookup("--question","What city?","--include","Iris","city","--at","2")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout)["context"]["sources"],[1,2])
        self.assertNotEqual(lookup("--draft").returncode,0)

    def test_demo_is_disposable(self):
        command = Path(__file__).resolve().parents[2]/"memory"
        p = subprocess.run([command,"--demo","--json"],cwd=self.file.parent,
                           capture_output=True,text=True,check=True)
        result = json.loads(p.stdout)
        self.assertEqual(result["before"]["context"]["sources"],[1,2])
        self.assertEqual(result["after"]["context"]["sources"],[1,6])
        self.assertEqual(result["missing"]["context"]["status"],"clarify")
        self.assertTrue(result["restored"])
        self.assertEqual(result["writes"],6)
        self.assertEqual(list(self.file.parent.iterdir()),[self.file])

    def test_gap_precedes_name_choice_and_follow(self):
        args = dict(rank="source",mode="book",label="reading",score=lambda *a:[1.0,1.125],
                    choose=wrong_call,names=["Iris","Sam"],follow="city",min_gap=.25)
        with patch.object(self.b,"lookup",side_effect=wrong_call):
            y = self.b.resume("red journal",**args)
            self.assertEqual(y["status"],"uncertain-source")
            self.assertEqual(y["follow"]["status"],"skipped")
            self.assertEqual(y["gap"],.125)
            self.assertFalse(y["passages"])
            out = context(self.b,"red journal","What city?",draft=wrong_call,**args)
            self.assertEqual(out["context"]["status"],"clarify")
        result = self.b.resume("red journal",mode="book",label="reading",rank="source",
                               score=args["score"], min_gap=.125)
        self.assertEqual(result["status"],"retrieved")
        one = self.b.resume("red journal",rank="source",score=lambda *a:[1.0],min_gap=0)
        self.assertIsNone(one["gap"])
        self.assertEqual(one["status"],"uncertain-source")
        for value in (-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                self.b.resume("journal",rank="source",min_gap=value,score=wrong_call)
        with self.assertRaises(ValueError):
            self.b.resume("journal",min_gap=1)

    def test_reopen_gap_uses_original_losses(self):
        self.b.summarize("w",lambda texts,names:[(t,t) for t in texts])
        scores = iter([[1.0,2.0],[3.0,3.0625]])
        result = self.b.resume("gallery",mode="book",label="reading",rank="note",reopen=2,
                               score=lambda *a:next(scores),min_gap=.1)
        self.assertEqual(result["gap"],.0625)
        self.assertEqual(result["status"],"uncertain-source")

    def test_citation_check(self):
        from reading_context import citation_check, citation_status
        old = citation_check("Lily departed from Boston.",[1,2])
        self.assertEqual(old,dict(missing=[1,2],unexpected=[],complete=False))
        wrong = citation_check("Unrelated [#2] [#3]",[1,2])
        self.assertEqual(wrong,dict(missing=[1],unexpected=["3"],complete=False))
        self.assertIn("unknown #3",citation_status(wrong))
        good = citation_check("[#1] and [#2] and [#2].",[1,2])
        self.assertTrue(good["complete"])
        self.assertIn("review",citation_status(good))

    def test_stop_before_guessing(self):
        args = dict(names=["Iris","Sam"],choose=wrong_call,draft=wrong_call,follow="city")
        with patch.object(self.b,"lookup",side_effect=wrong_call):
            absent = context(self.b,"nothing applicable","?",mode="book",label="reading",**args)
            self.assertEqual(absent["reason"],"no-overlap")
            tied = context(self.b,"journal","?",rank="source",mode="book",label="reading",
                           score=lambda *a:[.1,.1],**args)
            self.assertIsNone(tied["answer"])
            self.assertEqual(tied["reason"],"tie")
            self.b.summarize("mix",lambda texts,_:[
                              ("Sam read Iris's journal.","short") for t in texts])
            mixed = context(self.b,"journal","?",read="note",**args)
            self.assertEqual(mixed["reason"],"name-evidence")
            self.assertEqual(mixed["context"]["status"],"clarify")
            self.assertIsNone(mixed["answer"])

    def test_incomplete_note_backlog(self):
        texts = []
        def score(rows,*args):
            texts.append(rows)
            return [float(i+1) for i,_ in enumerate(rows)]
        def write(rows,*args):
            return [("Iris read a journal.","Alex read a journal.") for _ in rows]
        opts = dict(rank="note",reopen=1,mode="book",label="reading",score=score)
        with self.assertRaises(ValueError):
            self.b.resume("journal",**opts)
        for n in (0,1):
            if n:
                self.b.summarize("w",write,limit=n)
            r = self.b.resume("journal",pending="source",**opts)
            ctrl = self.b.resume("journal",rank="source",mode="book",label="reading",score=score)
            self.assertEqual(r.pop("fallback"),"pending-notes")
            self.assertEqual(r,ctrl)
            self.assertIn("gallery",texts[-2][1])
        for constraint in (dict(read="note"),dict(writer="w")):
            with self.assertRaises(ValueError):
                self.b.resume("journal",**opts,pending="source",**constraint)
        self.b.summarize("w",write)
        normal = self.b.resume("journal",**opts,pending="source")
        self.assertEqual(normal,self.b.resume("journal",**opts))
        self.assertIn("reopened",normal)
        self.b.store.db.execute("UPDATE notes SET source='bad' WHERE stamp=1")
        with self.assertRaisesRegex(ValueError,"different source"):
            self.b.resume("journal",pending="source",**opts)
