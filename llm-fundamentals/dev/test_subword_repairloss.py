"""Synthetic checks for F393 schedules, actual loss routing, cosine and score bounds."""
from unittest import TestCase,main

import numpy as np
import torch
from torch import nn

import audit387
import audit393
import repairloss_terms as terms
import sidecue_repair as head


eq = np.testing.assert_array_equal


class Frozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('key',torch.randn(512,8*16)/16)

    def read(self,values):
        return (values.flatten(1)@self.key).reshape(-1,8,16)


class Objectives(TestCase):
    def setUp(self):
        torch.manual_seed(70)
        self.rows = torch.randn(32,5,512,dtype=torch.half)
        self.labels = torch.randint(16,(32,8))
        self.order = torch.randperm(len(self.rows))
        self.tree = Frozen()
        self.model = head.Repair('Side',head.stats(self.rows))

    def test_donors_and_labels(self):
        donor = terms.donor(32)
        eq(donor,np.roll(np.arange(32),16))
        old = self.rows.clone()
        for mode in terms.MODES:
            x,target,ids = head.source(terms.batch(self.rows,self.labels,self.order,mode))
            eq(ids,self.labels[self.order])
            eq(x,self.rows[self.order,:4].float())
            take = donor[self.order.numpy()] if mode=='Wrong' else self.order.numpy()
            eq(target.flatten(1),self.rows[take,4].float())
        eq(self.rows,old)

    def test_independent_gradients(self):
        def gradient(mode,buffer):
            self.model.zero_grad(set_to_none=True)
            loss,t,h,_ = terms.objective(self.tree,mode)(self.model,buffer)
            expected = t if mode=='Text' else h if mode=='Latent' else t+.5*h
            self.assertEqual(loss.item(),expected.item())
            loss.backward()
            return self.model.last.weight.grad.clone()
        base = terms.batch(self.rows,self.labels,self.order,'Blend')
        wrong = terms.batch(self.rows,self.labels,self.order,'Wrong')
        grads = {k:gradient(k,base) for k in ('Blend','Latent','Text')}
        self.assertTrue(torch.equal(grads['Text'],gradient('Text',wrong)))
        self.assertFalse(torch.equal(grads['Latent'],gradient('Latent',wrong)))
        changed = base.clone()
        changed[:,-8:] = changed[:,-8:].roll(1,0)
        self.assertTrue(torch.equal(grads['Latent'],gradient('Latent',changed)))
        self.assertFalse(torch.equal(grads['Text'],gradient('Text',changed)))
        self.assertFalse(torch.equal(grads['Blend'],gradient('Wrong',wrong)))

    def test_sibling_similarity(self):
        matrix = np.zeros((1,8,2,5))
        matrix[:,:,:,:3] = [4,9,1]
        matrix[:,:,:,3:] = [6,-1]
        goal = dict(answer=1.,sibling=-.5,margin=1.5)
        self.assertEqual(terms.alignment(matrix),goal)
        self.assertEqual(audit393.similarity(matrix),goal)
        matrix[0,0,1,3] = 12
        with self.assertRaises(AssertionError):
            terms.alignment(matrix)


class Scoring(TestCase):
    def test_location_and_complete_answer(self):
        truth = np.zeros((12,8,8))
        pred = truth.copy()
        pred[2,5,0] = 3
        pos = np.tile(np.arange(8),(12,1))
        pos[0,0] = 3
        count,metric = terms.score(pos,pred,truth,truth)
        independent,_ = audit387.record(pos,pred,truth,truth)
        self.assertEqual(count,independent)
        self.assertEqual(count['ids'],767)
        self.assertEqual(count['joint'],94)
        self.assertEqual(count['exact'],95)
        self.assertEqual(metric.shape,(12,2))

    def test_bounds_and_disposition(self):
        rng = np.random.default_rng(393)
        truth = np.zeros((100,8,8))
        pos = np.tile(np.arange(8),(100,1))
        pos[0,0] = 3
        scores,counts = {},{}
        for mode in terms.MODES:
            pred = truth.copy()
            if mode!='Blend':
                pred[:,:,0] = rng.integers(2,size=(100,8))
            _,scores[mode] = terms.score(pos,pred,truth,truth)
            _,counts[mode] = audit387.record(pos,pred,truth,truth)
        training = {k:dict(reason='complete',steps=head.STEPS) for k in terms.TRAIN}
        expected = terms.compare(scores,training)
        self.assertEqual(expected['decision'],'success')
        audit393.recount(dict(training=training,**expected),counts)
        scores['Text'] = scores['Blend']
        self.assertEqual(terms.compare(scores,training)['decision'],'negative')
        training['Latent']['reason'] = 'timeout'
        self.assertEqual(terms.compare(scores,training)['decision'],'negative')
        training['Wrong']['reason'] = 'timeout'
        self.assertEqual(terms.compare(scores,training)['decision'],'inconclusive')

    def test_pilot(self):
        history = {'0':dict(acc=.8),'2000':dict(acc=.7),'4000':dict(acc=.5)}
        self.assertFalse(terms.stop(history,4000))
        history['2000']['acc'] = .599
        self.assertTrue(terms.stop(history,4000))


if __name__=='__main__':
    main()
