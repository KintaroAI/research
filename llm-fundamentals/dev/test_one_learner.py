"""F111 controls use restored copies and a synthetic excerpt only."""
from pathlib import Path
import os
import unittest
import numpy as np
import torch
import one_learner as one
from one_learner import eb,te,lr

class Branch(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(one.select(np.arange(64)%4),dict(Most=0,Least=0))
        self.assertEqual(one.select(np.full(64,2)),dict(Most=2,Least=0))
        self.assertEqual(one.select(np.array([2]*32+[1]*32)),dict(Most=1,Least=0))

    def test_incomplete(self):
        for array in [np.ones(63),np.ones(65),np.full(64,4),np.full(64,-1)]:
            with self.assertRaises(AssertionError):
                one.select(array)

    def test_only_kept_copy_changes(self):
        te.configure()
        d=Path(os.environ['BASE'])/'SG/00064'
        chosen,arms=one.branch(d)
        ref=eb.returns.restore(one.load(d/'Table.pt'),eb.SEED)
        row=torch.arange(129,device='cuda')%26+97
        least=eb.fingerprints(arms['Least'])
        onepred=lr.update(arms['Most'],0,row)
        expected=lr.update(ref,chosen['Most'],row)
        np.testing.assert_array_equal(onepred,expected)
        self.assertEqual(least,eb.fingerprints(arms['Least']))
        self.assertEqual(eb.fingerprints(arms['Most']),
                         {k:[v[chosen['Most']]] for k,v in eb.fingerprints(ref).items()})
        other=eb.returns.restore(eb.fork.model_state(*arms['Most']),eb.SEED)
        for trial in [other,arms['Most']]:
            lr.update(trial,0,row)
        self.assertEqual(eb.fingerprints(other),eb.fingerprints(arms['Most']))
