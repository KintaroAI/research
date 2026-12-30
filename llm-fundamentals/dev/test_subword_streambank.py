"""F389. Synthetic tests for disjoint resets, causality, story units and thresholds."""
import unittest

import numpy as np

import audit389
import streambank_plan as panel
from subword_streambank import pad512
import streambank_probe as probe
from test_subword_confirm import Confirm,Finalists,Acceptance,Width,Long,StoryBank,Prekeys

eq = np.testing.assert_array_equal


class Streambank(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3894)
        self.meta,self.frames = panel.schedule(True)
        self.active = self.rng.integers(10000,size=(256,288))
        self.fill = self.rng.integers(10000,size=(480,64))

    def test_reconstruct(self):
        audit389.verify_schedule(self.meta,self.frames,self.active,self.fill,True)
        expected,_ = audit389.reconstruct(False)
        eq(panel.schedule(False)[0],expected)
        broken = self.meta.copy()
        broken[0,2] += 1
        with self.assertRaises(AssertionError):
            audit389.verify_schedule(broken,self.frames,self.active,self.fill,True)

    def test_future_hidden(self):
        frame = self.frames[0]
        self.assertTrue(frame['live'].max()<656)
        live,q = panel.materialize(self.active,self.fill,self.meta,frame,0)
        self.active[self.meta[:,0]>0] = 0
        self.active[:,256:] = 0
        self.fill[400:] = 0
        current,ask = panel.materialize(self.active,self.fill,self.meta,frame,0)
        eq(live,current)
        eq(q,ask)
        self.assertNotEqual(q.max(),0)

    def test_rotations(self):
        gaps = np.stack([panel.gaps(self.meta,r) for r in range(3)])
        eq(np.sort(gaps,axis=0),np.tile(np.array([[0],[32],[96]]),(1,len(self.meta))))
        for frame in self.frames:
            outputs = [panel.materialize(self.active,self.fill,self.meta,frame,r) for r in (0,1,2)]
            where = frame['live']<256
            for r in (0,1,2):
                a,q = outputs[r]
                b,u = outputs[(r+1)%3]
                eq(q,u)
                eq(a[~where],b[~where])
                self.assertTrue((a[where]!=b[where]).any(1).all())
        with self.assertRaises(AssertionError):
            panel.gaps(self.meta,3)

    def test_eviction_and_pairing(self):
        meta,frames = panel.schedule(False)
        examined = []
        for w,frame in enumerate(frames):
            bank = frame['live'][frame['bank']]
            if w>0:
                prior = frames[w-1]['live'][frames[w-1]['bank']]
                drop = 3072+(480 if w<4 else 0)
                eq(bank[:,:-drop],prior[:,drop:])
            labels,yes,no = panel.visibility(frame,len(meta))
            ask = frame['query'].ravel()
            eq(ask[yes],ask[no])
            self.assertTrue((labels[no]<0).all())
            self.assertTrue((24575-labels[yes]>=3072*meta[ask[yes],2]).all())
            examined.extend(ask[yes])
        eq(np.sort(examined),np.arange(3840))

    def test_padding(self):
        for n in (1,64,384,512,1920):
            x = self.rng.integers(10000,size=(n,96))
            padded = pad512(x)
            eq(padded[:n],x)
            self.assertEqual(len(padded),512*((n+511)//512))
            eq(padded[-1],x[-1])

    def test_nested_budgets(self):
        a = dict(budgets=[dict(visits=12,lexical=[[1,2,3]]),dict(visits=22,lexical=[[1,2,4]])])
        audit389.compare(a,a)
        b = dict(budgets=list(reversed(a['budgets'])))
        with self.assertRaises(AssertionError):
            audit389.compare(a,b)
        self.assertEqual(len(a['budgets']),2)

    def test_counts(self):
        rows = []
        for r in (0,1,2):
            for f in self.frames:
                label,yes,no = panel.visibility(f,256)
                ids = f['query'].ravel()[yes]
                rows.append(dict(id=ids,gap=panel.gaps(self.meta,r)[ids],delay=self.meta[ids,2],
                            age=383-label[yes],suffix=ids,full=ids))
        result = probe.table(rows,256)
        eq(result['id'][0],np.arange(256))
        rows[0]['gap'][:] = 32
        with self.assertRaises(AssertionError):
            probe.table(rows,256)

    def test_paired_intervals(self):
        self.assertEqual(probe.tests(),5)
        x = probe.draws(10)
        eq(x.sum(1),np.full(5000,10))
        expected = np.random.default_rng(3893).integers(10,size=(5000,10))
        eq(x@np.arange(10),expected.sum(1))


if __name__=='__main__':
    unittest.main()
