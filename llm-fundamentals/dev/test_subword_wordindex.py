"""F333. No GPU, model weights or archived test data required."""
import unittest
import numpy as np

import audit333
from recall_panel import Words
import wordindex_probe as probe
import wordindex_score as score

eq=np.testing.assert_array_equal


def lexicon():
    surface=[b' .']*10000
    surface[100:110]=[b' apple',b' plum',b' Fern',b'\n\n',b' few',b' tail',b'book',b' another',b' ',b'book']
    return Words(surface,np.arange(10000,0,-1))


def examples():
    h=np.zeros((8,2144),dtype='<u2')
    h[:,1]=100
    h[1,-159]=100
    h[2,-50]=100
    h[3,111]=103
    h[4,-160]=106
    h[5,0]=106
    h[6,160]=101
    h[7,32]=102
    raw=np.zeros((8,10000),dtype='<u2')
    raw[:,100]=0x4150
    raw[:,101]=0x4120
    raw[7,102]=raw[7,100]
    return h,raw


class WordIndex(unittest.TestCase):
    def test_budget(self):
        eq([probe.budget(n) for n in (1,2,3,4,8,16,32,33)],[1,2,3,3,4,5,6,7])
        self.assertEqual(probe.controls(),6)
        self.assertEqual(score.boundaries(),6)

    def test_recent_and_earlier(self):
        h,raw=examples()
        actions,state,_=probe.route(h,raw,lexicon(),probe.SIZES,1)
        eq(actions['Index'][:,-1],[31,0,0,31,31,31,31,31])
        self.assertFalse(state['hit'][0,-2])
        self.assertTrue(state['hit'][0,-1])
        self.assertEqual(actions['Guard'][0,-1],31)
        self.assertEqual(actions['Boundary'][3,-1],0)
        self.assertFalse(state['hit'][2,-1])
        eq(actions['Recent'],np.zeros((8,6)))
        self.assertEqual(actions['Margin'][7,-1],0)

    def test_separate_oracle(self):
        h,_=examples()
        pos,age=probe.located(h,np.full(8,100),lexicon(),np.array([0,0,-3,112,0,0,0,0]))
        eq(pos,[1,1985,-1,-1,1,1,1,1])
        eq(age,[31,0,0,0,31,31,31,31])

    def test_exact_duplicates(self):
        h,_=examples()
        last,prev,eligible,blank=probe.index(h,lexicon())
        self.assertEqual(last[1,100],1985)
        self.assertEqual(prev[1,100],1)
        self.assertEqual(prev[0,100],-1)
        self.assertFalse(eligible[4,-64])
        self.assertFalse(eligible[5,0])
        self.assertEqual(blank[3],112)

    def test_ties(self):
        h,raw=examples()
        actions,signal,_=probe.route(h,raw,lexicon(),probe.SIZES,1)
        self.assertEqual(signal['word'][7,-1],100)
        self.assertEqual(signal['where'][7,-1],1)
        self.assertEqual(actions['Capital'][7,-1],31)
        self.assertEqual(actions['Peak'][1,-1],0)

    def test_empty(self):
        h,raw=examples()
        h[:]=0
        actions,state,_=probe.route(h,raw,lexicon(),probe.SIZES,1)
        self.assertFalse(state['hit'].any())
        for k in actions:
            self.assertFalse(actions[k].any())
        eq(state['word'],np.full((8,6),-1))

    def test_temporal_cuts(self):
        seq=np.arange(2593,dtype='<u2')[None]
        h,y,s=probe.cuts(seq,np.repeat([[1]],8,axis=1))
        eq(h[:,-1]+1,y)
        eq(y,2144+np.arange(8)*64)
        eq(s,1-np.arange(8)*64)
        eq(h[:,0],np.arange(8)*64)

    def test_no_future(self):
        seq=np.arange(2593,dtype='<u2')[None]
        h,y=probe.excerpts(seq)
        seq[:,2144:]=0
        revised,changed=probe.excerpts(seq)
        eq(revised[0],h[0])
        self.assertNotEqual(changed[0],y[0])

    def test_whole_exchange(self):
        pairs,other=probe.exchange(8,8)
        eq(other[other],np.arange(64))
        eq(other%8,np.tile(np.arange(8),8))
        self.assertFalse((other==np.arange(64)).any())
        x=np.full(64,2.)
        report=score.interval(x,pairs,x>0)
        self.assertEqual(report,dict(estimate=2,count=64,ci95=[2,2]))

    def test_unqueried_pair(self):
        h,q=examples()
        h[:]=0
        choices,state,_=probe.route(h[:,-288:],q,lexicon(),(3,),2)
        bank=np.zeros((8,3,2))
        bank[0::2,0,0]=1
        bank[1::2,0,1]=1
        out=score.paired(choices,state,np.zeros(4),bank)
        self.assertEqual(out['neither'],4)
        self.assertEqual(out['arms']['Guard']['wins_on_neither'],4)

    def test_independent_recount(self):
        lex=lexicon()
        rng=np.random.default_rng(42)
        h=np.where(rng.random((32,2144))<.10,rng.integers(100,110,(32,2144)),0).astype('<u2')
        h[:,1:12]=0
        h[:12,2:5]=[100,101,102]
        raw=rng.integers(0x3f00,0x4150,size=(32,10000),dtype='<u2')
        raw[:,:100]=0
        a,g,_=probe.route(h,raw,lex,probe.SIZES,8)
        _,partners=probe.exchange(4,8)
        audit333.check_batch(h,raw,raw[partners],(lex.surface,lex.kind,lex.spaced,lex.left,lex.right),probe.SIZES,a,g)
        a['Guard'][0,0]=1
        with self.assertRaises(AssertionError):
            audit333.check_batch(h,raw,raw[partners],(lex.surface,lex.kind,lex.spaced,lex.left,lex.right),probe.SIZES,a,g)


if __name__=='__main__':
    unittest.main()
