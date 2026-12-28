"""F126. Distinguish training masks, private moments, actual storage and quality limits."""
from copy import deepcopy
import unittest
import numpy as np
import torch

from choose_style import ARMS, W, job, restrict, inventory, stamp



class Masks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        model = job.te.Model(200,0,2701)
        opt = job.slow_optimizer(model)
        learner = ([model], [opt], [0])
        cls.row = torch.arange(129)
        job.step(learner,cls.row,'Single',None,None)
        cls.start = job.model_state(*learner)

    def test_separate(self):
        sizes = (314624,316416,364032,380160,380160,315008)
        for arm,size in zip(ARMS,sizes,strict=True):
            learner = job.restore(self.start,2)
            keys = restrict(learner,arm)
            counts = inventory(learner,keys)
            self.assertEqual(counts,dict(private=size,weights=W+size,moments=4*size,bytes=4*(W+5*size)))
            before = stamp(learner,keys)
            raw,index = job.step(learner,self.row,'Winner',None,None)
            after = stamp(learner,keys)
            self.assertEqual(index,0)
            np.testing.assert_array_equal(raw[:,0],raw[:,1])
            self.assertEqual(before['fixed'],after['fixed'])
            for k in ('models','optimizers','steps'):
                self.assertEqual(before[k][1],after[k][1])
                self.assertNotEqual(before[k][0],after[k][0])
            disk = job.model_state(*learner)
            self.assertEqual(len(disk[0]['opt']['state']),len(keys))
            for k,v in disk[1]['model'].items():
                self.assertEqual(v.data_ptr()==disk[0]['model'][k].data_ptr(),k not in keys)

    def test_unshared(self):
        learner = job.restore(self.start,2)
        keys = restrict(learner,'Early')
        x = learner[0][1].embed.weight
        with torch.no_grad():
            x.set_(x.clone())
        with self.assertRaises(AssertionError):
            inventory(learner,keys)


    def test_depth(self):
        model=job.te.Model(200,0,2701)
        from choose_style import independent
        groups={k:{n for n,p in model.named_parameters() if independent(k,n,p)} for k in ARMS}
        for a,layer in [('Early','first'),('Late','last')]:
            self.assertEqual(groups[a]-groups['Feedforward'],
                             {layer+'.qkv.weight',layer+'.out.weight'})
        for a in ARMS[1:-1]:
            self.assertLess(groups['Feedforward'],groups[a])
        self.assertFalse(groups['Feedforward'] <= groups['Two'])
