import tempfile
from pathlib import Path
import unittest

from reading_index import Library
from reading_clues import catch_up,through,samples,search,MODES
from reading_clue_check import fixture
from reading_note_cases import winners
from reading_note_scores import credit


class TestClues(unittest.TestCase):
    def test_samples(self):
        for n in range(50):
            for m in range(n+1):
                for spaced in (True,False):
                    order=samples(n,m,spaced)
                    self.assertEqual(len(order),m)
                    self.assertEqual(order,sorted(set(order)))
                    self.assertTrue(all(1<=k<=n for k in order))
        self.assertEqual(samples(32,16,True),list(range(2,33,2)))
        self.assertEqual(samples(32,16,False),list(range(17,33)))
        self.assertEqual(fixture(),7)

    def test_ages(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"library.db"
            with Library(path,create=True) as db:
                with db.batch():
                    for j in range(32):
                        db.append("bells green" if j%5 else "violet bell")
                with self.assertRaises(ValueError):
                    search(db,"violet")
                self.assertEqual(catch_up(db)["pairs"],32)
                state={m:search(db,"violet bells green",mode=m) for m in MODES}
                self.assertEqual(len({r["reads"] for r in state.values()}),1)
                with self.assertRaises(ValueError):
                    with db.batch():
                        db.append("green")
                        catch_up(db)
                        raise ValueError()
                self.assertEqual(db.clock,32)
                self.assertEqual(through(db),32)
                db.append("violet bell")
                self.assertEqual(catch_up(db)["pairs"],1)
                self.assertEqual(catch_up(db)["pairs"],0)
            with Library(path,readonly=True) as db:
                for mode in MODES:
                    self.assertEqual(state[mode],search(db,"violet bells green",mode=mode,at=32))
                    self.assertEqual(search(db,"violet bells",mode=mode,at=0)["hits"],[])

    def test_ranking(self):
        row=dict(modes=dict(pairs=dict(hits=[dict(stamp=j) for j in [2,1]])))
        entries=[dict(stamp=j,loss=dict(note=j,source=-j,extract=0)) for j in (2,1)]
        orders=winners(row,entries)
        self.assertEqual(orders,dict(note=[1,2],source=[2,1],extract=[2,1],rotate=[2,1]))

    def test_support(self):
        logs=[dict(answer=w) for w in "ABBA"]
        r=dict(hit=True,records=[dict(probes=[0,1],support=True,copy=True),
                                 dict(probes=[2,3],support=True,copy=True)])
        self.assertTrue(credit(r,logs)["strict"])
        r["records"][0]["support"]=False
        self.assertFalse(credit(r,logs)["strict"])
        self.assertTrue(credit(r,logs)["answer"])
