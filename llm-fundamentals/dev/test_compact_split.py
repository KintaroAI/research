"""F129. A backed up subset meets the shared weights several updates later."""
from copy import deepcopy
import unittest
import torch

import compact_split as s
import verify_compact_split as verify


class Backup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        net=s.job.te.Model(200,0,2701)
        cls.row=torch.arange(129)
        learner=([net],[s.job.slow_optimizer(net)],[0])
        s.job.step(learner,cls.row,'Single',None,None)
        cls.initial=s.job.model_state(*learner)

    def test_storage_and_clocks(self):
        for arm in s.ARMS:
            a=s.job.restore(self.initial,1)
            names=verify.smaller.names(arm)
            backup=s.keep(a,names)
            s.job.step(a,self.row,'Single',None,None)
            current=deepcopy(s.job.model_state(*a))
            counts=s.activate(a,arm,backup)
            split=s.job.model_state(*a)
            marks,c=verify.smaller.snapshot(split,arm)
            self.assertEqual(marks,s.stamp(a,names))
            self.assertEqual(c,counts)
            self.assertEqual(marks['steps'],[2,1])
            verify.inheritance(split,backup,current[0],self.initial[0],arm)
            for t in range(3):
                _,k=s.job.step(a,self.row,'Winner',None,None)
                after=s.stamp(a,names)
                self.assertEqual(marks['fixed'],after['fixed'])
                self.assertEqual(after['steps'][1-k],marks['steps'][1-k])
                self.assertNotEqual(marks['models'][k],after['models'][k])
                self.assertEqual(after['steps'][k],marks['steps'][k]+1)
                marks=after

    def test_reject_old_shared(self):
        a=s.job.restore(self.initial,1)
        names=verify.smaller.names('Interface')
        backup=s.keep(a,names)
        s.job.step(a,self.row,'Single',None,None)
        current=deepcopy(s.job.model_state(*a))
        s.activate(a,'Interface',backup)
        split=s.job.model_state(*a)
        key=next(k for k in current[0]['model'] if k not in names)
        split[1]['model'][key]=self.initial[0]['model'][key]
        with self.assertRaises(AssertionError):
            verify.inheritance(split,backup,current[0],self.initial[0],'Interface')
        with self.assertRaises(AssertionError):
            verify.smaller.snapshot(split,'Interface')

    def test_timing(self):
        for t in (4068,4096,4097):
            self.assertLess(verify.full.backup(t),t)
            self.assertLessEqual(t-verify.full.backup(t),64)
