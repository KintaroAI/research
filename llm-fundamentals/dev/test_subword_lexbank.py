"""F478. Known votes and damaged views, paired scoring and gate counterexamples."""
from copy import deepcopy
import unittest

import numpy as np

import audit478
import lexbank_index as ix
import lexbank_probe as probe

eq = np.testing.assert_array_equal


def synthetic():
    banks = []
    for b in range(2):
        n = 32
        ask = np.random.default_rng(4789+b).permutation(n)
        src = np.where(ask%2==b,ask+1,-1)
        wanted = ask+1
        short = np.tile(100+np.arange(16),(n,1))
        short[np.arange(n),1+ask%2] = wanted
        z = dict(short=short,pool=short,visited=short)
        reads = dict(recent=np.full((n,32),2.),located=np.full((n,32),1.9))
        c = {}
        for k in ix.ARMS:
            final = short[:,:2].copy()
            if k not in ('Shift','Even'):
                final[:,1] = wanted
            accepted = final[:,1]==src
            c[k] = dict(final=final,winner=final[:,1],accepted=accepted)
            reads[k+'-full'] = np.where(accepted[:,None],reads['located'],reads['recent'])
            reads[k+'-mix'] = reads['recent']-(accepted[:,None]*(.02+ask[:,None]*.0001))
        banks.append(probe.record(ask,src,z,c,reads))
    t = probe.pair(banks)
    report = probe.assess(t)
    return banks,t,report


class Controls(unittest.TestCase):
    def test_postings(self):
        x = np.zeros((24,128),'u2')
        x[:,0] = 1
        x[20,:4] = [1,2,3,4]
        x[21,:4] = [1,3,2,4]
        q = np.zeros((3,96),'u2')
        q[0,:4] = [1,2,3,4]
        q[1,:4] = [1,3,2,4]
        letters = np.arange(10000)>0
        posting = ix.Posting(x,letters)
        result = posting.batch(q)
        eq(result['pool'][:2,0],[20,21])
        eq(result['pool'][2,:16],np.arange(16))
        eq(result['work'][2,:5],[0,0,0,0,16])
        self.assertEqual(posting.posting[1],list(range(16)))
        self.assertEqual(posting.df,ix.counter(x,letters).df)
        self.assertLessEqual(result['work'][:,2].max(),256)
        v = np.ones((3,128),'f2')
        key = np.zeros((24,128),'f2')
        key[3] = 1
        top = ix.decide('RareKeys',q,None,None,result['pool'],key,v)
        eq(top[:,1],[3,3,3])
        key.fill(0)
        eq(ix.decide('RareKeys',q,None,None,result['pool'],key,v)[:,1],[0,0,1])

    def test_shift(self):
        q = np.zeros((16,96),'u2')
        q[:,0] = np.arange(16)
        short = np.tile(np.arange(16),(len(q),1))
        feature = dict(weights=np.zeros((len(q),15,3)))
        feature['weights'][:,13,0] = 5
        plain = ix.decide('Literal',q,short,feature,None,None,None)
        shifted = ix.decide('Shift',q,short,feature,None,None,None)
        eq(plain[:,1],np.full(16,14))
        eq(shifted[:,1],1+(13-(1+np.arange(16)%14))%15)
        self.assertFalse((plain[:,1]==shifted[:,1]).any())
        for k in ('Even','Literal','Shift','Blend'):
            a = ix.decide(k,q,short,feature,None,None,None)
            eq(a,audit478.verify_choices(k,dict(short=short,**feature,counts=None),q,None,None))

    def test_cost(self):
        letters = np.ones(10000,bool)
        x = np.zeros((16,128),'u2')
        q = np.zeros((4,96),'u2')
        tree = ix.Large()
        self.assertEqual(ix.rt.budget(ix.N),(1150,192))
        count = ix.counter(x,letters)
        inverted = ix.Posting(x,letters)
        rare = inverted.batch(q)
        feature = count.lookup(x,q,rare['pool'][:,:16])
        out = ix.work(feature,rare,tree,np.zeros((128,11),'i8'),count,inverted)
        self.assertEqual(out['positions'],{k:1302 for k in ix.ARMS})
        self.assertEqual(out['literal']['record_ids'],4*15*128)
        self.assertEqual(out['rare']['record_ids'],4*16*128)
        self.assertEqual(out['extra_postings']['postings'],32)

    def test_aggregation(self):
        rows,t,r = synthetic()
        audit478.aggregate(rows,t,r)
        self.assertEqual(r['details']['Literal']['all']['finalists'],32)
        self.assertEqual(r['details']['Shift']['all']['finalists'],16)
        self.assertEqual(r['decision']['direct'],'success')
        self.assertEqual(r['decision']['tree'],'negative')
        self.assertEqual(r['decision']['substitute']['Rare'],'success')
        r['changes']['Literal_Even']['coverage'][0] += .01
        with self.assertRaises(AssertionError):
            audit478.aggregate(rows,t,r)

    def test_guards(self):
        d = synthetic()[2]['changes']
        for name,key,i,value,category,expected in [
            ('Literal_Even','coverage',0,-.021,'direct','negative'),
            ('Literal_Even','coverage',1,-.051,'direct','inconclusive'),
            ('Literal_Even','relative',1,-.001,'direct','inconclusive'),
            ('Literal_Even','missing',0,-.001,'direct','negative'),
            ('Literal_Shift','delta',1,0,'direct','inconclusive'),
            ('Literal_Shift','shards',1,-.0001,'direct','negative'),
            ('Literal_Even','present',0,.009,'Rare','inconclusive'),
            ('Rare_Literal','keep90',1,-.0001,'Rare','inconclusive'),
            ('Rare_Literal','keep95',0,-.0001,'Rare','negative'),
            ('Rare_Literal','relative',0,-.001,'Rare','negative'),
        ]:
            amended = deepcopy(d)
            amended[name][key][i] = value
            decision = probe.verdict(amended)
            self.assertEqual(decision,audit478.decision(amended))
            self.assertEqual((decision if category=='direct' else decision['substitute'])[category],expected)


if __name__=='__main__':
    unittest.main()
