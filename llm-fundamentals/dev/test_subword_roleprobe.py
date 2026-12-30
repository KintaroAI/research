"""F297 CPU-only synthetic tests. No checkpoint or empirical key is used."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

import audit297 as audit
import handoff_search as old
import roleprobe_panel as panel
import roleprobe_score as score


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path.home()/'data/research/llm-fundamentals'
        cls.f257 = Path(os.environ.get('F257_CORPUS',root/'exp_00257/001_corpus'))
        f285 = Path(os.environ.get('F285_PANEL',root/'exp_00285/001_handoff'))
        with np.load(f285/'panel.npz') as file:
            cls.archive = dict(file)
        cls.fit,cls.pieces = panel.generate(cls.f257,cls.archive)
        for s in panel.SIZES:
            cls.fit[s+'text'] = np.array([b''.join(cls.pieces[i] for i in x) for x in cls.fit[s]])

    def test_strings(self):
        audit.check_fit(self.fit,self.archive,self.f257)
        fit = dict(self.fit,q=self.fit['q'].copy())
        fit['q'][0] = self.archive['q'][0]
        with self.assertRaises(AssertionError):
            panel.check(fit,self.archive,self.pieces)
        for fold in range(8):
            pairs = panel.PAIRS[panel.train_pairs(fold)]
            self.assertEqual(len(pairs),84)
            self.assertFalse(np.isin(pairs,[2*fold,2*fold+1]).any())

    def test_artificial(self):
        score.controls(self.fit,self.archive)

    def test_accuracy(self):
        x = np.array([0.,1e-9,-1e-9,1.01e-9,-1.01e-9,1.,-2.])
        self.assertEqual(score.credit(x).tolist(),[1,1,1,2,0,2,0])
        np.testing.assert_array_equal(score.credit(x),audit.votes(x))
        self.assertEqual(score.credit(x).astype(int).tolist(),(2-score.credit(-x)).tolist())
        rng = np.random.default_rng(297)
        sim = rng.normal(size=(2,1536,4,4))
        oq,op = self.archive['oq'],self.archive['op']
        expected = np.stack([old.votes(old.aligned(self.archive,m),'roles')[1] for m in sim])
        np.testing.assert_array_equal(score.margins(sim,oq,op),expected)
        np.testing.assert_array_equal(audit.gap(sim,oq,op),expected)

    def test_replay(self):
        rng = np.random.default_rng(297)
        # Known synthetic geometry plus independent nuisance coordinates.
        train,test = panel.artificial(self.fit,self.archive,'mention')
        for split in (train,test):
            for s,v in split.items():
                split[s] = np.column_stack([v+rng.normal(0,.1,v.shape),rng.normal(size=(len(v),4))])
        test['calp'],test['calq'] = rng.normal(size=(2,100,7))
        ref = {}
        for view,s in [('main','qp'),('event','qe')]:
            sim = old.matrix(self.archive,test,s)
            credit,_ = old.votes(old.aligned(self.archive,sim),'roles')
            ref[view] = dict(Mock_roles=(credit*12).astype('u1'))
        raw,stats,hashes,rows = score.evaluate(self.fit,self.archive,train,test,ref,'Mock')
        self.assertEqual(len(hashes['held']),24)
        self.assertEqual(rows.shape,(2,1536))
        self.assertEqual(stats,json.loads(json.dumps(stats,allow_nan=False)))
        audit.replay(self.fit,self.archive,train,test,raw)
        verified = audit.summarize(self.archive,stats,raw,audit.draws())
        np.testing.assert_array_equal(rows,verified)
        raw['credit'][0,0,0,0,0,0] ^= 1
        with self.assertRaises(AssertionError):
            audit.replay(self.fit,self.archive,train,test,raw)


if __name__=='__main__':
    assert __debug__
    unittest.main()
