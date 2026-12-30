"""F387 tests of the head, interventions, exact-change counts and gates."""
from unittest import TestCase,main

import numpy as np
import torch

import audit387 as audit
import sidecue_repair as head
import subword_sidecue as run

eq = np.testing.assert_array_equal


class Head(TestCase):
    def setUp(self):
        torch.manual_seed(15)
        self.x = torch.randn(32,5,512,dtype=torch.half)
        self.ids = torch.randint(0,10000,(32,8))
        self.ids[0,-1] = 9999

    def test_identity_and_gradient(self):
        x = self.x[:,:4]
        for key in ('Self','Side'):
            model = head.Repair(key,head.stats(x))
            same = model(x)
            self.assertTrue(torch.equal(same.flatten(1),x[:,2].float()))
            same.square().mean().backward()
            self.assertTrue(model.last.weight.grad.norm()>0)
            self.assertTrue(model.first.weight.grad.norm()==0)
            with torch.no_grad():
                model.last.weight.normal_(std=.02)
            altered = model(head.donor(x,False))
            self.assertEqual(torch.equal(model(x),altered),key=='Self')

    def test_identical_donor_quotes(self):
        q = np.arange(256).reshape(4,8,8)
        q[0,0] = q[2,0]
        x = self.x[:,:4].clone()
        x[0,3] = x[16,3]
        wrong = head.donor(x,False)
        self.assertEqual(run.cue_swaps(q,x,wrong),2)
        with self.assertRaises(AssertionError):
            run.cue_swaps(q,x,x)

    def test_target_cut(self):
        data = head.combine(self.x,self.ids)
        orig,hidden,ids = head.source(data)
        self.assertTrue(torch.equal(ids,self.ids))
        self.assertTrue(torch.equal(hidden.flatten(1),self.x[:,4].float()))
        altered = data.clone()
        altered[:,2048:] *= -1
        self.assertTrue(torch.equal(head.source(altered)[0],orig))
        with self.assertRaises(AssertionError):
            head.source(data.half())

    def test_placement_and_donors(self):
        address = torch.randint(0,8,(4,8))
        direct = self.x[:,:4].clone()
        sparse = run.select(direct,address)
        packet = dict(direct=head.signatures(direct),routed=head.signatures(sparse))
        for k in ('Self','Side'):
            packet[k+'Routed'] = head.signatures(head.channels(sparse,k))
            packet[k+'Direct'] = head.signatures(head.channels(direct,k))
        for k,flag in (('DonorRoot',True),('DonorCue',False)):
            packet[k] = head.signatures(head.donor(direct,flag))
        audit.intervention(address.numpy(),packet)
        packet['DonorRoot'] = packet['DonorCue']
        with self.assertRaises(AssertionError):
            audit.intervention(address.numpy(),packet)


class Scoring(TestCase):
    def test_counts_and_controls(self):
        y = np.zeros((16,8,8))
        loc = np.tile(np.arange(8),(16,1))
        loc[0,0] = 1
        pred = y.copy()
        pred[1,2,7] = 1
        rows,result = run.by_row(loc,pred,y,y)
        expected,metric = audit.record(loc,pred,y,y)
        self.assertEqual(rows,expected)
        self.assertEqual(rows['found'],127)
        self.assertEqual(rows['joint'],126)
        self.assertEqual(rows['ids'],1023)
        self.assertEqual(rows['lost'],1)
        eq(metric['ids']/64,result['ids'])

    def test_thresholds(self):
        rng = np.random.default_rng(10)
        truth = np.zeros((64,8,8))
        loc = np.tile(np.arange(8),(64,1))
        result,counts = {},{}
        training = {k:dict(steps=head.STEPS,reason='complete') for k in ('Self','Side')}
        for k in ('Self','Side','Unchanged','SideDirect','DonorCue','DonorRoot'):
            pred = truth.copy()
            if k not in ('Side','SideDirect'):
                pred[:,:,0] = rng.integers(2,size=(64,8))
            _,result[k] = run.by_row(loc,pred,truth,truth)
            _,counts[k] = audit.record(loc,pred,truth,truth)
        comparison = run.compare(result,training)
        self.assertEqual(comparison['decision'],'success')
        audit.gates(dict(training=training,**comparison),counts)
        result['Self'] = result['Side']
        self.assertEqual(run.compare(result,training)['decision'],'negative')
        training['Side']['reason'] = 'timeout'
        self.assertEqual(run.compare(result,training)['decision'],'inconclusive')

    def test_stop(self):
        history = {'0':dict(acc=.75),'2000':dict(acc=.65),'4000':dict(acc=.7)}
        self.assertFalse(head.stop(history,4000))
        history['4000']['acc'] = .69
        self.assertTrue(head.stop(history,4000))
        self.assertFalse(head.stop(history,2000))


if __name__=='__main__':
    main()
