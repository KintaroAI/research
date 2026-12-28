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

class Competition(unittest.TestCase):
    def test_parent_and_ties(self):
        from single_score import contest
        old=np.ones((2,128,4))
        old[:,:,1:]=2
        copy=np.ones((2,128))
        copy[:,32:]=9
        mask=np.array([[True,True,False,False],[False,False,True,True]])
        r=contest(old,old,copy,mask,0)
        np.testing.assert_array_equal(r['Add'][0],[0,4])
        np.testing.assert_array_equal(r['Replace'][0],[4,4])
        np.testing.assert_array_equal(r['Replace'][2],[2,3])
        np.testing.assert_array_equal(r['Add'][2],[3,3])
        self.assertGreater(r['Replace'][1][0],r['Add'][1][0])
        copy[:,32:]=0
        np.testing.assert_array_equal(contest(old,old,copy,mask,0)['Add'][0],r['Add'][0])

    def test_acquisition_requires_new_skill(self):
        from single_score import contest, summarize
        old=np.ones((3072,128,4))
        r=contest(old,old,old[:,:,0],np.ones((len(old),4),bool),1)
        status=summarize(r,1)['Add']
        self.assertTrue(status['checks']['retain'])
        self.assertFalse(status['checks']['acquire'])
        self.assertFalse(status['passed'])

    def test_same_child_version(self):
        from single_score import contest, summarize
        old=np.ones((3072,128,4))
        copy=old[:,:,0]*.8
        r=contest(old,old,copy,np.ones((len(old),4),bool),0)
        results=summarize(r,0)
        self.assertEqual(results['Current']['groups']['H']['changed'],0)
        self.assertEqual(results['Add']['groups']['H']['changed'],0)
        self.assertEqual(results['Add']['groups']['H']['copy'],512)
        self.assertEqual(summarize(r,2)['Add']['groups']['H']['changed'],512)
