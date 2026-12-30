"""F377. Unit tests of inverse transfer notation, group masks and causal scoring."""
import math
import unittest

import numpy as np
import torch

import handoff377_panel as panel
import handoff377_lm as lm
import handoff377_probe as probe
import audit377


class Words:
    """Each leading-space item and each punctuation mark is a single ID."""
    def __init__(self):
        self.parts={}

    def encode(self,s):
        import re
        parts=re.findall(r' [a-zA-Z]+|[.,]',s)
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
        cls.data={k:panel.source(cls.tok,k,[]) for k in panel.SPLITS}

    def test_templates(self):
        self.assertEqual(panel.render('Two',0,0,0,0,0),' Jack gave a ball to Bob today.')
        self.assertEqual(panel.render('Two',0,1,1,1,0),' Today Bob received the ball from Jack.')
        self.assertEqual(panel.render('Two',0,1,1,1,1),' Today Jack received the ball from Bob.')
        for k,d in self.data.items():
            audit377.examples(self.tok,d,k=='One',set())

    def test_damage(self):
        d=self.data['Two']
        read=d['ids'].copy()
        read[::160,0]=65535
        b=panel.eligible(d,read)
        self.assertEqual(len(b),96)
        np.testing.assert_array_equal(np.flatnonzero(~b),np.arange(0,96,10))
        self.assertLess(b.mean(),.9)

    def test_shortcuts(self):
        for k,d in self.data.items():
            b=panel.eligible(d,d['ids'])
            z=probe.qualify(k,d,d['ids'],b)
            for name,m in z.items():
                t=audit377.feature(name,d,dict(read=d['ids']))
                np.testing.assert_array_equal(t,m)
            u=probe.measure(k,d,z['Rule'],b)[0]['eligible']
            self.assertEqual((u['paired'],u['total']),(1.,1.))
            if k=='Two':
                x=probe.measure(k,d,z['Mention'],b)[0]['eligible']
                self.assertEqual(x['crossing'],[[1.,1.],[0.,0.]])

    def test_fixed_choice(self):
        d=self.data['One']
        scores=np.tile([0,1],(256,1))
        result=probe.measure('One',d,scores,np.ones(32,bool))[0]['eligible']
        self.assertEqual((result['paired'],result['total']),(0.,.5))

    def test_cosine(self):
        d=self.data['Two']
        x=np.random.default_rng(6).normal(size=(len(d['ids']),32))
        a=probe.score(x,d)
        b=audit377.feature('Matched',d,dict(Matched=x))
        np.testing.assert_allclose(a,b,atol=1e-14)

    def test_shift(self):
        d=self.data['One']
        x=lm.rows(d).numpy()
        np.testing.assert_array_equal(x[:,12:],d['ids'][d['r'].ravel()])
        np.testing.assert_array_equal(x[:,:8],d['ids'][d['q']].repeat(2,axis=0))
        self.assertEqual(x.shape,(512,20))

    def test_likelihood(self):
        logits=torch.zeros((4,8,10000))
        logits[:,0,0]=5.
        y=torch.zeros(4,8,dtype=torch.long)
        cost=lm.bits(logits,y).numpy()
        np.testing.assert_allclose(cost[:,0],math.log2(1+9999*math.exp(-5)))
        np.testing.assert_allclose(cost[:,1:],math.log2(10000))


if __name__=='__main__':
    unittest.main()
