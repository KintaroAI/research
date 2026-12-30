"""F378. Qualification of swaps, held directions and unchanged alternative identities."""
import re
import unittest

import numpy as np
import seller_data as source
import seller_probe as probe
import audit378
import handoff377_panel as prior


class Words:
    def __init__(self):
        self.parts={}

    def encode(self,s):
        parts=re.findall(r" [a-zA-Z]+|'s|[.,]",s)
        assert ''.join(parts)==s
        ids=[self.parts.setdefault(t,len(self.parts)) for t in parts]
        return type('Sequence',(),dict(ids=ids))()

    def decode(self,x):
        words=list(self.parts)
        return ''.join(words[j] for j in x)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok=Words()
        cls.data={k:prior.source(cls.tok,k,[]) for k in ('One','Two')}
        cls.data['Charge']=source.charge(cls.tok,cls.data['Two'])

    def test_charge(self):
        d=self.data['Charge']
        self.assertEqual(self.tok.decode(d['ids'][0]),' Jack charged Bob for a ball today.')
        self.assertEqual(self.tok.decode(d['ids'][12]),' Bob paid Jack for the ball today.')
        d0=self.data['Two']
        for k in ('q','r','position','inverse','y'):
            np.testing.assert_array_equal(d[k],d0[k][:1024])

    def test_direction(self):
        z={k:dict(read=d['ids']) for k,d in self.data.items()}
        ok={k:prior.eligible(self.data[k],v['read']) for k,v in z.items()}
        probe.controls(self.data,z,ok)
        for k,d in self.data.items():
            for m,x in probe.rules(d,d['ids']).items():
                hits=probe.vote(x,d['y'])
                full=probe.rates(k,d,hits,ok[k])
                check=audit378.metric(k,d,hits,np.ones(len(hits),bool))
                self.assertEqual(full,check)
                if k=='Charge' and m=='Preposition':
                    self.assertEqual(full['paired'],[1.,0.])

    def test_lexical(self):
        d=source.meanings(self.tok,self.data['Two'])
        concept=np.eye(3)[np.arange(1536)//512]
        self.assertEqual(probe.meanings(d,concept)[0]['rate'],1.)
        self.assertEqual(probe.meanings(d,np.ones_like(concept))[0]['ties'],3072)

    def test_generation(self):
        frames=source.forms(self.tok)
        self.assertEqual(frames.shape,(8,128,8))
        batch=source.generate(np.random.default_rng(7),frames,np.arange(500,1000),2)
        for i,(a,b) in enumerate(batch['ids']):
            y=batch['match'][i]
            z=batch['displaced'][i]
            self.assertEqual((y!=z).sum(),128)
            self.assertTrue(((a[::2]!=a[1::2]).sum(1)==2).all())
            self.assertTrue(((b[y]!=b[z]).sum(1)==2).sum()==128)

    def test_pilot(self):
        rng=np.random.default_rng(84)
        a=rng.normal(size=(8,256,24))
        ix=np.stack([rng.permutation(256) for _ in range(8)])
        b=a[np.arange(8)[:,None],ix.argsort(1)]
        packet=np.stack((a,b),axis=1)
        self.assertEqual(probe.pilot(packet,ix)['rate'],1.)
        self.assertEqual(probe.pilot(packet,ix[:,np.arange(256)^1])['rate'],0.)
        self.assertEqual(probe.pilot(np.ones_like(packet),ix)['ties'],2048)


if __name__=='__main__':
    unittest.main()
