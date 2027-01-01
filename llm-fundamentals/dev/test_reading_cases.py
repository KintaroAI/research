import unittest

from reading_cases import Requests, make_reads, resolve, correct, majority, passages
from reading_routes import Reference
from reading_index import terms


class ReaderTests(unittest.TestCase):
    def test_isolation(self):
        a={"body":"Hike with Lily","alt":"Hike with Lucy"}
        b={"body":"Stay with Lucy","alt":"Stay with Lily"}
        q={"pair":["Lily","Lucy"],"stamp":1,"base":0}
        self.assertEqual(passages(q,[2,1],[a,b],1),[b["body"],a["alt"]])
        self.assertEqual(passages(q,[2],[a,b],1),passages(q,[2],[a,b],0))
        self.assertIsNone(majority(["Lily and Lucy"],q["pair"]))
        self.assertEqual(majority(["Lily. Lily! Lucyshire."],q["pair"]),0)

    def test_credit(self):
        logs=[dict(answer=x) for x in "ABBA"]
        row=dict(probes=list(range(4)),hit=True,copy=True)
        self.assertTrue(resolve(row,logs)["strict"])
        for outputs in ("BAAB","AABA","ABAB","AABB","AXBA"):
            self.assertFalse(correct(list(outputs)))
        with self.assertRaises(AssertionError):
            resolve(dict(row,hit=False),logs)
        misses=dict(probes=[0,1,0,1],hit=False,copy=False)
        self.assertFalse(resolve(misses,logs)["answer"])

    def test_bounded(self):
        docs=[dict(stamp=i+1,body="Candle wicks and lamps",alt=None) for i in range(300)]
        ref=Reference(docs)
        limited=ref.query("Candle",299)
        self.assertEqual(limited["candidates"],list(range(284,300)))
        self.assertEqual(ref.query("candle",299,exhaustive=True)["candidates"],list(range(1,300)))
        self.assertEqual(ref.query("candle",299,allowed={1,2,3})["candidates"],[1,2,3])
        self.assertEqual(ref.query("candle",0)["candidates"],[])
        self.assertEqual(terms("LAMPS and lamp"),("lamp",))

    def test_cache(self):
        cache=Requests()
        self.assertEqual([cache.add(q) for q in ["question","Question","question"]],[0,1,0])
