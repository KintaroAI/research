"""Failure modes of incremental search, including stale visibility after a restart."""
import sqlite3
from pathlib import Path
import tempfile
import unittest

from reading_index import Library,terms,FREQ,POST,LABEL


class IndexTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path=Path(folder.name)/"space #1?.db"
        with Library(self.path,create=True,ignored=["Amy"]) as lib:
            with lib.batch():
                lib.append("Amy packed her yellow suitcase.", "book")
                lib.append("The new atlas is ready.", "project")
                lib.append("We moved the suitcase to the train.", "book")
                lib.append("Which suitcase?", "elsewhere")

    def test_incremental(self):
        with Library(self.path,readonly=True) as lib:
            self.assertEqual(lib.clock,4)
            self.assertEqual(lib.recent(at=0),[])
            self.assertEqual(lib.recent(at=2,label="book"),[1])
            self.assertEqual(lib.recent(at=4,label="book"),[3,1])
            self.assertEqual(lib.search("Amy suitcase",at=2)["frequencies"],{"suitcase":1})
            self.assertEqual(lib.search("suitcase",at=4)["frequencies"],{"suitcase":3})
            self.assertEqual(lib.search("suitcase",label="book")["hits"][0]["stamp"],3)
            self.assertEqual(lib.search("suitcases yellow")["hits"][0]["stamp"],1)
            self.assertEqual(lib.search("Amy")["hits"],[])
            self.assertEqual(lib.read(1)["body"],"Amy packed her yellow suitcase.")
            self.assertEqual(lib.search("suitcase",at=0)["hits"],[])
            with self.assertRaises(sqlite3.OperationalError):
                lib.append("future")
            with self.assertRaises(ValueError):
                lib.read(4,3)
            for at in (5,-1,True,2.5):
                with self.assertRaises(ValueError):
                    lib.search("suitcase",at=at)
        with self.assertRaises(ValueError):
            Library(self.path,ignored=[])
        with self.assertRaises(FileExistsError):
            Library(self.path,create=True)

    def test_future(self):
        with Library(self.path) as db:
            a=db.search("suitcase yellow")
            with db.batch():
                for i in range(257):
                    db.append("more yellow suitcases")
            b=db.search("suitcase yellow")
            self.assertEqual(b["reads"],32)
            self.assertEqual(len(b["candidates"]),16)
            self.assertEqual(b["hits"][0]["stamp"],261)
            self.assertEqual(a,db.search("suitcase yellow",at=4))
        with Library(self.path,readonly=True) as db:
            self.assertEqual(a,db.search("suitcase yellow",at=4))
            self.assertEqual(b,db.search("suitcase yellow"))

    def test_transaction(self):
        with Library(self.path) as db:
            with self.assertRaises(ValueError):
                with db.batch():
                    db.append("secret")
                    db.append("")
            self.assertEqual(db.clock,4)
            self.assertEqual(db.search("secret")["frequencies"],{})
            self.assertEqual(db.append("visible"),5)
            for text in ("",None,"a"*8193,"\0","  "):
                with self.assertRaises(ValueError):
                    db.append(text)
            self.assertEqual(db.clock,5)

    def test_plans(self):
        with Library(self.path) as lib:
            for sql,params in ((FREQ,("yellow",5)),(POST,("yellow",5,16)),(LABEL,("book",5,3))):
                plan=str(list(lib.db.execute("EXPLAIN QUERY PLAN "+sql,params)))
                self.assertIn("SEARCH",plan)
                self.assertNotIn("SCAN",plan)
                self.assertNotIn("TEMP B-TREE",plan)

    def test_budgets(self):
        keys=["term"+chr(i//26+97)+chr(i%26+97) for i in range(240)]
        text=" ".join(keys)
        self.assertEqual(len(terms(text)),192)
        with Library(self.path) as db:
            with db.batch():
                for _ in range(32):
                    db.append(text)
            r=db.search(text)
            self.assertEqual((r["lookups"],r["reads"],len(r["keys"])),(96,192,12))
