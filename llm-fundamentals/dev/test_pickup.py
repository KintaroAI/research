"""Fast tests for the bounded collection and versioned decision."""
from pathlib import Path
import tempfile
import unittest

from reading_collection import collection
from reading_index import Library
from pickup_questions import follow
from pickup_rank import policies
from pickup_visits import Timeline, visits


class TestPickup(unittest.TestCase):
    def test_book(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"archive.db"
            with Library(path, create=True) as store, store.batch():
                store.append("fish", "book")
                store.append("fish", "other")
                for i in range(256):
                    store.append("rail", "book")
            with Library(path, readonly=True) as store:
                old = collection(store,"fish","book",at=257)
                self.assertEqual(old["hits"][0]["stamp"],1)
                self.assertEqual(old["hits"][1]["stamp"],257)
                new = collection(store,"fish","book")
                self.assertEqual(new["hits"][0]["stamp"],258)
                self.assertNotIn(1,new["candidates"])
                self.assertEqual(collection(store,"this","book",k=1)["hits"], new["hits"][:1])
                self.assertEqual(collection(store,"fish","missing")["hits"],[])

    def test_spending_and_ties(self):
        self.assertIsNone(policies([])["picks"]["open4"])
        items = [dict(stamp=i,rank=i,note=5-i,source=1,note_width=1,source_width=6) for i in range(6)]
        p = policies(items)
        self.assertEqual(p["picks"]["open4"],2)
        self.assertEqual(p["picks"]["open2"],4)
        self.assertEqual(p["count"],5)
        self.assertEqual(p["costs"]["open4"],p["costs"]["budget"])
        items[0]["source_width"] = 50
        self.assertIsNone(policies(items)["picks"]["budget"])

    def test_follow(self):
        pairs = ("Lily Lucy","Ben Max","Tom Sam","Mia Amy","Anna Emma","Sara Rose","Tim Bob","Jack John")
        qs = [dict(pair=p.split(),stamp=1) for p in pairs]
        t = Timeline(visits(qs,2048,True),2048)
        self.assertEqual([t.time(i) for i in (1,512,513,2048)],[17,528,545,2080])
        row = dict(source=17,at=2080,stage="final",arm="oracle",
                   versions=[dict(probes=[0,1],present=[True,False],copy=0),
                             dict(probes=[1,0],present=[False,True],copy=1)])
        logs = [dict(answer=a) for a in "AB"]
        self.assertTrue(follow(row,qs[0],logs,t)["strict"])
        self.assertFalse(follow(row,qs[0],logs,t,stale=True)["answer"])
        other = follow(dict(row,source=18),qs[0],logs,t)
        self.assertTrue(other["answer"])
        self.assertFalse(other["strict"])
        row["versions"][0]["present"][0] = False
        self.assertIsNone(follow(row,qs[0],logs,t)["rows"][0]["visit"])
        logs[0]["answer"] = "B"
        self.assertEqual(follow(row,qs[0],logs,t)["accepted"],0)
