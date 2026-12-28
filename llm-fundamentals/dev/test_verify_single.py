"""CPU-only fixtures for the independent F111 audit."""
import unittest

import numpy as np
import torch

import verify_single as check


class Verification(unittest.TestCase):
    def test_selector_and_count_ties(self):
        scores = np.array([[0.,1.],[.25,0.],[0.,.25],[1.,0.]])
        np.testing.assert_array_equal(check.modes(scores,.25), [0,-1,-1,1])
        self.assertEqual(check.select([0,32,32,0]), {'Most':1,'Least':0})
        self.assertEqual(check.select([16]*4), {'Most':0,'Least':0})

    def test_prefix_only_and_parent_exclusion(self):
        old = np.ones((3,128,4),np.float32)
        old[:,:32,1:] = 2
        current = old.copy()
        current[:,:32,0] = .5
        single = np.ones((3,128),np.float32)
        single[:,32:] = 9
        mode = np.array([0,1,-1])
        result = check.replay(old,current,single,mode,0)
        expected = {'Original':[0,2,0], 'Current':[6,8,6], 'Retrospective':[5]*3,
                    'Add':[0,4,0], 'Replace':[4]*3, 'Alone':[4]*3}
        for k, ids in expected.items():
            np.testing.assert_array_equal(result[k][0],ids)
        np.testing.assert_array_equal(result['Replace'][2],[2,3,4])
        np.testing.assert_array_equal(result['Add'][2],[3,3,5])
        np.testing.assert_allclose(result['Add'][1],np.array([1,9,1])/np.log(2))
        single[:,32:] = 0
        after = check.replay(old,current,single,mode,0)
        for name in check.METHODS:
            np.testing.assert_array_equal(after[name][0],result[name][0])

    def test_lineage_and_gates(self):
        ids = np.zeros(3072,dtype=np.uint8)
        bpc = np.ones(3072)
        calls = np.full(3072,4)
        copy = bpc.copy()
        copy[-512:] -= .05
        current = ids+6
        current[0] = 8
        row = dict(Original=(ids,bpc,calls),Current=(current,bpc,calls),
                   Add=(ids+4,copy,calls+1))
        result = check.summarize(row,0)
        self.assertEqual(result['Current']['groups']['S']['changed'],1)
        self.assertEqual(result['Add']['groups']['S']['changed'],0)
        self.assertEqual(result['Add']['groups']['S']['copy'],512)
        self.assertEqual(result['Add']['prefixes'],15360)
        self.assertTrue(result['Add']['passed'])
        copy[2048:2304] += .04
        result = check.summarize(row,3)['Add']
        self.assertEqual(result['groups']['S']['changed'],512)
        self.assertEqual(result['worst'],'end-S')
        self.assertFalse(result['passed'])
        self.assertEqual(result['checks'],dict(acquire=True,near_current=True,retain=False))

    def test_strict_early_and_joint_decision(self):
        reports = {o:dict(early_gap=-.001,final_gap=-.03,points={'65536':{
            'Most':dict(overall=True),'Least':dict(overall=o=='SG')}}) for o in check.ORDERS}
        self.assertEqual(check.verdict(reports),dict(early=True,lasting=True,Most=True,Least=False))
        reports['GS']['early_gap'] = 0.
        self.assertEqual(check.verdict(reports),dict(early=False,lasting=False,Most=True,Least=False))

    def test_optimizer_mutations(self):
        w = torch.zeros(562176)
        moments = dict(step=torch.tensor(101.),exp_avg=w.clone(),exp_avg_sq=w.clone())
        opt = dict(param_groups=[dict(params=[0])],state={0:moments})
        state = [dict(step=101,model={'x':w},opt=opt)]
        first = check.identify(state)
        moments['exp_avg'][0] = 1
        second = check.identify(state)
        self.assertEqual(first['models'],second['models'])
        self.assertNotEqual(first['optimizers'],second['optimizers'])
        moments['step'].fill_(102)
        with self.assertRaises(AssertionError):
            check.identify(state)
        moments['step'].fill_(101)
        w[1] = torch.nan
        with self.assertRaises(AssertionError):
            check.identify(state)


if __name__ == '__main__':
    unittest.main()
