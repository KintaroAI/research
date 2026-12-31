import unittest
import numpy as np

from memory_history import Catalog,FORMS,run_index,validate,revision_fixture,summarize
from memory_fingerprints import literal


class TestHistory(unittest.TestCase):
    def test_times(self):
        self.assertTrue(revision_fixture())
        for fresh in (True,False):
            catalog=Catalog(fresh)
            operations=catalog.stream(512,True)
            keys=[list(range(catalog.count)) for _ in FORMS]
            trace,stats,_=run_index(operations,keys)
            validate(operations,keys,trace)
            self.assertEqual(stats["512"]["right"],256)
            broken=trace.copy()
            broken[0,0]=4
            with self.assertRaises(AssertionError):
                summarize(operations,broken)
            trace[0,0]=-1
            with self.assertRaises(AssertionError):
                validate(operations,keys,trace)

    def test_grammar(self):
        c=Catalog(True)
        for id in range(64):
            facts=literal(c.text(id,"original"))
            for f in FORMS:
                self.assertEqual(literal(c.text(id,f)),facts)
                self.assertNotEqual(literal(c.text(id^1,f)),facts)
        self.assertFalse(np.array_equal(c.stream(512,False),c.stream(512,True)))


if __name__=="__main__":
    unittest.main()
