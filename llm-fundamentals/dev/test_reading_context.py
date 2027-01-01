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
