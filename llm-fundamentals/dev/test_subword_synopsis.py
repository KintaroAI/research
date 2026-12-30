"""F275. Synthetic text fixtures and exact-overlap checks without models."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import audit275
import subword_synopsis as run
import synopsis_data as d
import synopsis_gallery as g


PIECES = [b'Lily'] + [(' '+w).encode() for w in
   'Lily a dog climb boat park boats tree rabbit moon rocket grew race white purple sand grass'.split()]


def row(j):
    stem = [3,4] if j<2 else [5,6]
    query = [0,*stem,8+j]+[2]*12
    seen = [7,6] if j==3 else stem
    passage = [1,*seen,12+j]+[2]*60
    surface,roots = d.candidate((query,[2]*32+passage),PIECES,'Lily')
    return d.Row(str(j),'shard',j,('test','Lily',0),96,tuple(query),tuple(passage),surface,roots)


class SynopsisTests(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(len(run.controls()),8)
        self.assertFalse(d.one_hero('The only one was Timmy','Tim'))
        self.assertFalse(d.one_hero('Lily and Bob came along','Lily'))
        self.assertTrue(d.one_hero('Lily climbed a tree. She saw a bird','Lily'))
        self.assertIsNone(d.visible([0,0],PIECES,0,1))
        self.assertIsNone(d.visible([0,0],PIECES,1,2))
        self.assertIsNone(d.visible([0,1],PIECES,0,3))

    def test_all_training_offsets(self):
        bank = [row(i) for i in range(4)]
        wanted = d.grams(bank)
        self.assertEqual(wanted.shape,(4,50))
        story = np.array(bank[1].p,dtype='<u2')
        for i in range(49):
            self.assertEqual(wanted[1,i+1].tobytes(),bytes(story[i:i+16]))
        x = np.arange(161,dtype='<u2')
        keys = np.stack([x[13:29],x[39:55],x[-16:],x[0:16]])
        keys[0,6] ^= 1  # same prefilter hash
        target = keys.view('V32')
        hits = d.training_hits(x,target,chunk=13)
        self.assertEqual(hits,set(map(bytes,keys[1:])))
        audit275.clean(x,{bytes(keys[0])},chunk=13)
        with self.assertRaises(AssertionError):
            audit275.clean(x,{bytes(keys[-1])},chunk=13)

    def test_gallery(self):
        bank = [row(j) for j in range(4)]
        self.assertTrue(d.tied(*bank[:2],'surface'))
        self.assertTrue(d.tied(*bank[2:]))
        self.assertFalse(d.tied(*bank[2:],'surface'))
        self.assertTrue(d.separate(bank[:2],bank[2:]))
        self.assertFalse(d.separate(bank[:2],bank[:2]))
        groups,count = d.select(bank)
        self.assertEqual(count,1)
        self.assertEqual(len(groups['hard_pilot']),1)
        features,target,rec = d.pack(groups)
        self.assertEqual(len(rec['hard_pilot']),1)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            digest = run.store(out,features,target,PIECES,False)
            self.assertEqual(digest,run.store(out,features,target,PIECES,True))
            q,p = g.load_fields(out,'hard_pilot')
            labels = g.load_labels(out,'hard_pilot')
            self.assertEqual(labels['exact'].sum(),2)
            scores = g.lexical(q,p,labels,PIECES,[1]*len(PIECES))
            self.assertEqual(scores['stem_count']['four']['estimate'],.5)
            self.assertEqual(scores['stem_count']['two']['estimate'],.5)
            self.assertEqual(scores['content_count']['exact_two']['estimate'],.5)
            self.assertEqual(g.paired(scores['word'],scores['word'])['two']['estimate'],0.)

    def test_directions(self):
        t = np.array([[3,1,0,2],[2,1,3,0]])
        r = t[:,[1,0,3,2]]
        exact = np.array([[True,True,False,False],[False,False,False,False]])
        labels = dict(truth=t,rival=r,exact=exact)
        known = np.eye(4)[t]
        x = np.stack((known,np.eye(4)[r].transpose(0,2,1)),axis=1)
        rec = g.evaluate(x,labels)
        for k in ('four','two','exact_two'):
            self.assertEqual(rec[k]['forward'],1.)
            self.assertEqual(rec[k]['backward'],0.)
            self.assertEqual(rec[k]['estimate'],.5)
        self.assertEqual(rec['exact_two']['queries'],4)
        self.assertEqual(rec['exact_two']['groups'],1)
        audit275.recount(known,t,r,g.evaluate(known,labels))
        reg = g.evaluate(known,dict(truth=t,rival=-np.ones_like(t),exact=exact*False))
        self.assertEqual(set(reg),{'four'})
        with self.assertRaises(AssertionError):
            g.evaluate(known,dict(labels,rival=t))
        with self.assertRaises(AssertionError):
            g.evaluate(known,dict(labels,rival=np.roll(t,1,1)))

    def test_partial_ties(self):
        t = np.array([[1,3,2,0]])
        labels = dict(truth=t,rival=t[:,[1,0,3,2]],exact=np.ones_like(t,dtype=bool))
        s = np.eye(4)[t]*1e-10
        tie = g.evaluate(s,labels)
        known = g.evaluate(s*100,labels)
        self.assertEqual(tie['four']['ties'],8)
        self.assertEqual(g.paired(known,tie)['two']['ci95'],[.5,.5])
        self.assertEqual(g.paired(known,tie)['four']['ci95'],[.75,.75])


if __name__=='__main__':
    unittest.main()
