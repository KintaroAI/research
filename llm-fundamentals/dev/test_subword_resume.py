"""Synthetic F342 checks. No model archive, real targets or GPU access."""
import unittest

import numpy as np

from audit342 import exchange as second_exchange
from recall_panel import Words
import resume_panel
import resume_probe as probe

eq=np.testing.assert_array_equal


def vocab():
    pieces=[b' t']*10000
    pieces[100:108]=[b' bird',b' Fox',b' sunset',b' zebra',b' green',b'Bird',b'wing',b' .']
    return Words(pieces,np.arange(10000,0,-1))


def example():
    x=np.zeros((8,4,64),dtype='<u2')
    x[:,:,4]=np.arange(100,104)
    q=np.full((8,96),107,dtype='<u2')
    return x,q


class Resume(unittest.TestCase):
    def test_distinct_assignment(self):
        a,t=resume_panel.assignment()
        eq(np.sort(a.ravel()),np.arange(8704))
        eq(np.sort(t[:512]),np.arange(512))
        eq(np.sort(t[512:]),np.arange(512,8704))
        packet=dict(arrival=a,trials=t,windows=np.tile(np.arange(8704)[:,None],(1,192)))
        for pilot in (True,False):
            bank,trial,labels=resume_panel.split(packet,pilot)
            eq(bank[trial//4,trial%4],labels[:,:64])
            eq(np.bincount(trial%4),np.full(4,len(trial)//4))
            self.assertFalse(np.array_equal(np.arange(len(trial))%4,trial%4))

    def test_partner_quartets(self):
        t=resume_panel.assignment()[1][:512]
        partner,groups=probe.exchange(t//4)
        eq(partner[partner],np.arange(512))
        self.assertFalse((t[partner]//4==t//4).any())
        eq(groups.shape,(64,8))
        eq(np.sort(groups.ravel()),np.arange(512))
        a,b=second_exchange(t)
        eq(partner,a)
        eq(groups,b)

    def test_candidate_history(self):
        x,q=example()
        addr=np.arange(8)%4
        inp=probe.fetch(x,q,addr)
        eq(inp[:,:64],x[np.arange(8),addr])
        eq(inp[:,64:],q)

    def test_trigram(self):
        x,q=example()
        x[:,1]=101
        q[:]=101
        result=probe.trigrams(x,q,vocab().surface)
        eq(result[:,1],np.ones(8))
        eq(result.argmax(1),np.ones(8))

    def test_trigram_no_influence(self):
        x,q=example()
        a=probe.trigrams(x,q,vocab().surface)
        x[2:]=100
        q[2:]=100
        b=probe.trigrams(x,q,vocab().surface)
        eq(a[:2],b[:2])
        self.assertFalse(np.array_equal(a[2:],b[2:]))

    def test_peak(self):
        h,q=example()
        q[1,0]=100
        h[2,2,40]=100
        h[3,0,4]=107
        h[3,0,-1]=100
        raw=np.zeros((8,10000),dtype='<u2')
        raw[:,100]=0x4170
        raw[:,101]=0x4100
        z=probe.literals(h,q,raw,vocab())
        eq(z[:4,0],[0,1,2,1])
        eq(z[:4,0],z[:4,1])
        self.assertTrue(z[:,2].all())

    def test_index_exhaustion(self):
        h,q=example()
        raw=np.zeros((8,10000),dtype='<u2')
        raw[:,104]=0x4150
        raw[:,106]=0x4140
        raw[:,105]=0x4130
        raw[:,100]=0x4120
        z=probe.literals(h,q,raw,vocab())
        eq(z[:,0],np.zeros(8))
        eq(z[:,1],np.full(8,3))
        self.assertFalse(z[:,2].any())

    def test_cosine_and_sign(self):
        p=np.eye(4)
        q=p[:1]
        bits=np.zeros((4,48),dtype='u1')
        bits[1:]=255
        cosine,match=probe.learned(p,q,bits,bits[:1])
        eq(match,[[384,0,0,0]])
        eq(cosine,[[1,0,0,0]])

    def test_permutation(self):
        rng=np.random.default_rng(17)
        signals={m:rng.normal(size=(16,4)) for m in ('Trigram','Swap','Float','Sign')}
        signals.update(tie=probe.tie_breaks(16),price=rng.random((16,4,96)),
                       literal=rng.integers(0,4,(16,3)))
        values=probe.decisions(signals)
        for ix in (rng.permutation(16),np.r_[0,np.full(15,5)]):
            after=probe.decisions({k:v[ix] for k,v in signals.items()})
            for k in values:
                eq(values[k][ix],after[k])

    def test_cost_and_origin(self):
        n=32
        truth=np.arange(n)%4
        _,group=probe.exchange(np.arange(n)//4)
        scores={k:{'cost':np.tile((truth!=j)[:,None],(1,32)).astype('f8')}
                for j,k in enumerate(probe.FIXED)}
        scores['Suffix']=dict(cost=np.ones((n,32)))
        choices={k:truth.copy() for k in ('Trigram','Sign','Float','Peak','Index','Likelihood')}
        choices['Swap']=(truth+1)%4
        choices.update({k:np.full(n,j) for j,k in enumerate(probe.FIXED)})
        report=probe.evaluate(scores,choices,truth,group)
        self.assertEqual(report['decision'],'success')
        self.assertEqual(report['arms']['Random']['bits'],.75)
        self.assertEqual(report['arms']['Located']['bits'],0)
        choices['Trigram']=choices['Recent']
        self.assertEqual(probe.evaluate(scores,choices,truth,group)['decision'],'negative')

    def test_limits(self):
        self.assertEqual(probe.limits(),6)


if __name__=='__main__':
    unittest.main()
