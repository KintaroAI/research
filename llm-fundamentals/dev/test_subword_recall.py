"""F329. Synthetic text and scoring checks, requiring no GPU or real examples."""
import unittest

import numpy as np

from recall_panel import Words,instance,quota
import recall_probe as probe
from audit329 import locations,query_pairs,probabilities

eq=np.testing.assert_array_equal


def lexicon():
    piece=[b' filler']*100+[b' apple',b'Robin',b' fly',b' Blue',b' grey',b'\n\n',
                           b' red',b'cub',b'.',b' and',b',',b' end',b'!']
    freq=np.arange(len(piece),0,-1)
    return Words(piece,freq)


def article():
    x=np.zeros(300,dtype='<u2')
    x[2]=100
    x[70]=102
    x[160]=103
    x[289]=102
    return x


class Recall(unittest.TestCase):
    def test_first_and_unique(self):
        w=lexicon()
        x=article()
        j,c,k,h,y=instance(w,x)
        self.assertEqual((j,c,k,y),(289,69,1,102))
        eq(h,x[1:289])
        x[211]=102
        self.assertIsNone(instance(w,x))

    def test_internal_and_whole(self):
        w=lexicon()
        for index,word in [(224,105),(71,107),(290,101),(160,100)]:
            x=article()
            x[index]=word
            self.assertIsNone(instance(w,x))
        self.assertIsNone(instance(w,article()[:289]))

    def test_whole_and_singleton(self):
        w=lexicon()
        h=article()[1:289]
        h[2:10]=[107,107,108,101,103,0,107,109]
        a=w.mask(h[None])[0]
        self.assertFalse(a[0,1])
        self.assertTrue(a[0,5])
        self.assertFalse(a[0,6])
        kinds={i:v for i,v in enumerate(w.kind) if v}
        eq(np.flatnonzero(a),locations(h,w.surface,kinds))

    def test_quota(self):
        q={(j,k):200 for j in range(3) for k in [1,2]}
        self.assertEqual(quota(q),144)
        q[1,2]=135
        self.assertEqual(quota(q),126)
        q[1,2]=3
        with self.assertRaises(ValueError):
            quota(q)

    def test_bfloat_payload(self):
        raw=np.zeros((2,10000),dtype='<u2')
        raw[0,0]=0x3f80
        raw[1,1]=0xbf80
        prob=probe.distribution(raw)
        np.testing.assert_allclose(prob,probabilities(raw),rtol=1e-14,atol=0)
        self.assertAlmostEqual(prob[0,0]/prob[0,1],np.e)
        self.assertAlmostEqual(prob[1,1]/prob[1,2],1/np.e)
        np.testing.assert_allclose(prob.sum(-1),1.)

    def test_distribution_without_target(self):
        w=lexicon()
        h=article()[None,1:289].repeat(4,axis=0)
        raw=np.zeros((4,10000),dtype='<u2')
        raw[np.arange(4),[100,102,103,103]]=0x4080
        signal,decision=probe.rank(h,raw,w,probe.priority(4),True)
        eq(decision['Mass'],[0,1,2,2])
        eq(decision['Swap'],decision['Mass'][signal['switch']])
        eq(decision['FirstCap'],[2]*4)
        eq(signal['Count'],np.ones((4,3)))

    def test_peak_and_mass_differ(self):
        ids=np.arange(192).reshape(1,3,64)
        mask=np.ones_like(ids,dtype=bool)
        prob=np.zeros((1,192))
        prob[0,[2,3,64]]=[.3,.3,.4]
        mass,peak=probe.values(prob,ids,mask)
        self.assertEqual(mass.argmax(),0)
        self.assertEqual(peak.argmax(),1)
        mask[0,0,2]=False
        self.assertEqual(probe.values(prob,ids,mask)[0].argmax(),1)

    def test_starts(self):
        w=lexicon()
        h=np.zeros((5,288),'u2')
        h[0,15]=105
        h[1,62]=105
        h[2,[22,120]]=105
        h[3,190]=105
        eq(probe.starts(h,w.surface),[[0,0],[0,1],[1,1],[2,2],[2,2]])

    def test_pairing_and_shared_priorities(self):
        w=lexicon()
        x=np.zeros((96,96),'u2')
        x[:37,-1]=108
        x[37:56,-1]=110
        perm,pairs,keys=probe.exchange(x,w.surface)
        eq(perm[perm],np.arange(96))
        eq(np.sort(pairs.ravel()),np.arange(96))
        self.assertTrue((perm!=np.arange(96)).all())
        a,b,c=query_pairs(x,w.surface)
        for got,want in zip((a,b,c),(keys,pairs,perm),strict=True):
            eq(got,want)
        t=probe.priority(16,20)
        eq(t[16::2],t[17::2])

    def test_paired_view_read(self):
        records={}
        for i,name in enumerate(probe.FIXED):
            records[name]=dict(cost=np.full((4,32),i),pred=np.full((4,32),3*i),
                               names=np.full((2,2,2),i))
        x=probe.gather(records,np.array([0,1,1,2,1,2,2,0]),4)
        eq(x['cost'][:,0],[0,1,1,2])
        eq(x['pred'][:,1],[0,3,3,6])
        eq(x['names'][:,:,0],[[1,2],[2,0]])

    def test_thresholds(self):
        self.assertEqual(probe.threshold_checks(),5)
        metrics={k:dict(address=np.zeros(6),bits=np.ones(6)) for k in probe.CONTROLS}
        metrics['Mass']=dict(address=np.ones(6),bits=np.zeros(6))
        decision=probe.comparison(metrics,np.arange(6).reshape(3,2))
        self.assertEqual(probe.decision(decision),'success')
        metrics['Swap']=metrics['Mass']
        decision=probe.comparison(metrics,np.arange(6).reshape(3,2))
        self.assertEqual(probe.decision(decision),'negative')


if __name__=='__main__':
    unittest.main()
