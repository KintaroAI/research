"""F279 synthetic CPU controls. No checkpoint or training is needed."""
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import subword_depth as run
import audit279 as audit


def fixture(n=4):
    ids = np.arange(n*256).reshape(n,256)
    raw = dict(ids=ids)
    pred = np.empty((6,4,n,256),dtype='<u2')
    for d,size in enumerate(audit.SIZES):
        count = ids.size//size
        slots = np.zeros((count,2,256),dtype='<f2')
        slots[np.arange(count),:,np.arange(count)] = 1
        wire = slots.view('u1').reshape(count,-1)
        raw[f'wire{d}'] = wire
        for j in range(d):
            raw[f'down{d}{j}'] = raw[f'wire{j}']
        for k in range(4):
            choice = run.damage(wire,k).view('<f2').reshape(count,2,-1).argmax(axis=-1)
            donor = ids.reshape(-1,2,size//2)[choice,[0,1]]
            pred[d,k] = donor.reshape(n,256)
    return dict(**raw,pred=pred,loss=np.where(pred==ids,0.,2.))


class DepthTests(unittest.TestCase):
    def test_layout(self):
        # A deterministic binary tree, each leaf labeled by its physical index.
        def layer(length):
            x = torch.arange(1,length+1,dtype=torch.float32)
            return torch.stack([x,torch.ones_like(x)],1)
        nodes = [layer(256>>d) for d in range(6)]
        def expand(parents,d):
            children = parents.repeat_interleave(2,dim=0)
            children[:,0] = children[:,0]*2-1
            children[1::2,0] += 1
            return children
        leaves,costs = run.Deep.sampled(SimpleNamespace(expand=expand),nodes)
        torch.testing.assert_close(leaves,nodes[0].repeat(3,1))
        self.assertLess(costs.abs().max().item(),1e-6)
        for d,y in enumerate(nodes):
            ranged = y.reshape(8,-1,2)
            wanted = ranged[2*d:2*d+2] if d<4 else ranged
            torch.testing.assert_close(run.sample(y,d),wanted.reshape(-1,2))
        lengths = torch.tensor([512]*4+[2048]*2)
        expected = torch.arange(6,dtype=torch.float32)
        torch.testing.assert_close(run.text_terms(expected.repeat_interleave(lengths)),expected)

    def test_wire(self):
        audit.oracle()
        x = np.arange(8*1024,dtype='i8').reshape(8,-1)
        x = (x//35%251).astype('u1')
        for k in (1,2,3):
            altered = run.damage(x,k)
            np.testing.assert_array_equal(run.damage(altered,k),x)
            self.assertFalse(np.array_equal(altered,x))
        self.assertTrue(np.array_equal(run.damage(x,2)[:,512:],x[:,512:]))
        self.assertTrue(np.array_equal(run.damage(x,3)[:,:512],x[:,:512]))

    def test_packets(self):
        raw = fixture()
        self.assertEqual(audit.validation(raw['pred'][:,:2],raw['ids'])[5]['acc'],1.)
        item = audit.measure(raw,np.arange(100))
        self.assertEqual(item['descent']['50']['match'],1.)
        self.assertEqual(item['levels'][3]['first']['acc'],.5)
        self.assertEqual(item['levels'][5]['clean']['block'],1.)
        np.testing.assert_array_equal(audit.recount(raw,item),np.ones((6,4)))
        raw['pred'][0,1,0,0] += 1
        with self.assertRaises(AssertionError):
            audit.recount(raw,item)

    def test_shortcuts_and_decision(self):
        raw = fixture()
        ids = raw['ids']
        details = audit.measure(raw,np.arange(100))
        arms = dict(Copied=details,Trained=details)
        x = raw['pred'][:,0].copy()
        a = x.copy()
        a[5] = np.roll(a[5],1,axis=0)
        predictions = dict(Copied=a,Trained=x)
        rates = {k:(y==ids).mean(axis=-1) for k,y in predictions.items()}
        history = dict(reason='complete',steps=60000)
        data = audit.summary(predictions,ids,0,arms,history)
        self.assertEqual(data['decision'],'success')
        self.assertEqual(data['shortcuts']['Trained128_repeat'],.5)
        self.assertEqual(data['shortcuts']['Copied64_repeat'],.25)
        audit.independent(dict(**data,training=history,arms=arms),predictions,rates,ids,0)
        a[5] = x[5]
        self.assertEqual(audit.summary(predictions,ids,0,arms,history)['decision'],'negative')
        history.update(reason='budget',steps=14000)
        self.assertEqual(audit.summary(predictions,ids,0,arms,history)['decision'],'inconclusive')

    def test_stopping(self):
        good = [dict(acc=.9,shuffle=.1)]*6
        bad = [dict(acc=.05,shuffle=.02)]*6
        h = dict(zip(('5000','10000','20000','30000'),(bad,good,bad,bad)))
        self.assertEqual(audit.stop(h,10000),'complete')
        self.assertEqual(audit.stop(h,30000),'root')
        h['10000'] = bad
        self.assertEqual(audit.stop(h,10000),'short_depths')
        self.assertEqual(audit.stop(h,9000,True),'budget')

    def test_schedule(self):
        idx,rates = run.schedule(1500)
        self.assertEqual(idx.shape,(60000,8))
        self.assertTrue(idx.min()==0 and idx.max()==1244)
        reference = [(.00015*i/1000 if i<=1000 else
                      .000015+.0000675*(1+math.cos(math.pi*(i-1000)/59000))) for i in range(1,60001)]
        np.testing.assert_array_equal(rates,np.array(reference,dtype='f4'))

    @unittest.skipUnless(os.getenv('F257_CORPUS') and os.getenv('F263_TREE'),'open data locations')
    def test_alignment(self):
        ids = run.panel(Path(os.environ['F257_CORPUS']),'report')
        with np.load(Path(os.environ['F263_TREE'])/'Mean.npz') as old:
            np.testing.assert_array_equal(old['ids'][::4],ids[:,:64])


if __name__=='__main__':
    unittest.main()
