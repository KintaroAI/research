"""F295 CPU tests with saved markers, artificial decisions and random tables."""
import json
import os
from pathlib import Path
import unittest
import numpy as np
import torch

import audit295 as audit
import rowrepair_panel as bench
import subword_rowrepair as study


class Repair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path.home()/'data/research/llm-fundamentals'
        cls.f257 = Path(os.environ.get('F257_CORPUS',root/'exp_00257/001_corpus'))
        cls.f292 = Path(os.environ.get('F292_PANEL',root/'exp_00292/001_integrity'))
        cls.p = bench.make(cls.f257,cls.f292)
        cls.stream = audit.audit_panel(cls.p,cls.f257)
        cls.truth = bench.targets(cls.p)

    def test_panels(self):
        addresses,goals,index,cuts = study.layout(self.p)
        self.assertEqual((len(addresses),len(cuts)),(144499,310))
        np.testing.assert_array_equal(self.truth,goals[index])
        for i,(a,b) in enumerate(zip(cuts[:-1],cuts[1:],strict=True)):
            self.assertGreater(b,a)
            rows = self.p['rows'][i*32:(i+1)*32]
            np.testing.assert_array_equal(rows.ravel()[addresses[a:b]],goals[a:b])
        p = dict(self.p,positions=self.p['positions'].copy())
        p['positions'][7830] = p['positions'][0]
        with self.assertRaises(AssertionError):
            audit.audit_panel(p,self.f257)

    def test_tables(self):
        rng = np.random.default_rng(2951)
        values = rng.standard_normal((2,10000,256)).astype('f4')
        tensors = study.tables(*map(torch.from_numpy,values))
        alt = audit.tables(*values)
        for key,x in tensors.items():
            np.testing.assert_array_equal(x.numpy(),alt[key])
        self.assertEqual(list(bench.CASES),audit.METHODS)
        for t in bench.TABLES[1:]:
            self.assertEqual(bench.CASES[t+'Both'],(t,t))
            self.assertEqual(bench.CASES[t+'Input'],(t,'Current'))
            self.assertEqual(bench.CASES[t+'Output'],('Current',t))
        values[0,7] = 0
        with self.assertRaises(AssertionError):
            study.tables(*map(torch.from_numpy,values))

    def test_thresholds(self):
        study.controls()
        empty = np.zeros(0,bool)
        score = bench.tally(empty,empty,empty,empty)
        self.assertEqual((score['n'],score['accuracy'],score['median_rank']),(0,None,None))

    def test_decisions(self):
        p,t = self.p,self.truth
        for arm in ('Mean','Vector'):
            masks = bench.subsets(p,self.f292,arm)
            groups = audit.cohorts(self.f292,arm,p,t)
            base = np.tile(t,(2,1))
            with np.load(self.f292/('F263'+arm+'.npz')) as f:
                base[:,:7830] = f['natural'][[0,3]]
            base[:,7830::5] = (base[:,7830::5]+2)%10000
            raw = np.ones((2,len(t),3),dtype='<u2')
            raw[0,:,0] = raw[1,:,0] = t
            change = p['positions']%23==0
            raw[:,change,0] = (t[change]+3)%10000
            raw[:,change,1] = 9
            actual = bench.measure(p,masks,base,raw)
            recount = audit.recount(p,t,groups,base,raw)
            self.assertEqual(dict(**recount,**audit.evaluate(recount)),actual)
            self.assertEqual(json.loads(json.dumps(actual,allow_nan=False)),actual)
            examples = bench.examples(p,self.f257,base,raw[:,:,0])
            audit.verify_examples(examples,self.f257,p,self.stream,base,raw[:,:,0])
            raw[0,0,1] = 0
            with self.assertRaises(AssertionError):
                audit.recount(p,t,groups,base,raw)


if __name__=='__main__':
    assert __debug__
    unittest.main()
