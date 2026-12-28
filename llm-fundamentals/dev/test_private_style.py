"""F124. Distinguish training masks, private moments, actual storage and quality limits."""
from copy import deepcopy
import unittest
import numpy as np
import torch

from private_style import ARMS, W, job, restrict, inventory, stamp
from private_score import verdict, LIVE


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
        sizes = (3072,49408,197760,117248,197760,196608,314624)
        for arm,size in zip(ARMS,sizes,strict=True):
            learner = job.restore(self.start,2)
            keys = restrict(learner,arm)
            counts = inventory(learner,keys)
            self.assertEqual(counts,dict(private=size,weights=W+size,moments=4*size,bytes=4*(W+5*size)))
            before = stamp(learner,keys)
            raw,index = job.step(learner,self.row,'Lag',None,1)
            after = stamp(learner,keys)
            self.assertEqual(index,1)
            np.testing.assert_array_equal(raw[:,0],raw[:,1])
            self.assertEqual(before['fixed'],after['fixed'])
            for k in ('models','optimizers','steps'):
                self.assertEqual(before[k][0],after[k][0])
                self.assertNotEqual(before[k][1],after[k][1])
            disk = job.model_state(*learner)
            self.assertEqual(len(disk[0]['opt']['state']),len(keys))
            for k,v in disk[1]['model'].items():
                self.assertEqual(v.data_ptr()==disk[0]['model'][k].data_ptr(),k not in keys)

    def test_unshared(self):
        learner = job.restore(self.start,2)
        keys = restrict(learner,'Last')
        x = learner[0][1].embed.weight
        with torch.no_grad():
            x.set_(x.clone())
        with self.assertRaises(AssertionError):
            inventory(learner,keys)


class Gates(unittest.TestCase):
    def setUp(self):
        test = {k:dict(pair=1.) for k in LIVE}
        self.full = dict(probes={str(n):deepcopy(test) for n in (0,8192,12288)},online=test)
        self.full['probes']['0']['play']['pair'] = 1.2
        self.single = deepcopy(self.full)
        self.single['probes']['12288']['play']['pair'] = 1.3

    def test_pass(self):
        self.assertTrue(verdict(self.full,self.full,self.single)['passed'])

    def test_inclusive(self):
        a = deepcopy(self.full)
        a["online"]["play"]["pair"] = 1.03
        a["probes"]["12288"]["play"]["pair"] = 1.03
        self.assertTrue(verdict(a,self.full,self.single)["passed"])

    def test_every_metric(self):
        for key in LIVE:
            arm = deepcopy(self.full)
            arm['online'][key]['pair'] += .031
            self.assertFalse(verdict(arm,self.full,self.single)['passed'])
        for n in ('8192','12288'):
            for key in ('play','story'):
                arm = deepcopy(self.full)
                arm['probes'][n][key]['pair'] += .031
                self.assertFalse(verdict(arm,self.full,self.single)['passed'])

    def test_loss_after_early_lead(self):
        arm = deepcopy(self.full)
        arm['probes']['8192']['play']['pair'] -= .05
        tests = verdict(arm,self.full,self.single)['tests']
        self.assertTrue(tests['full'] and not tests['retain'])
