import math
import unittest

import numpy as np
import torch

import third_branch as b


class Gate(unittest.TestCase):
    def test_run(self):
        gate=b.bg.Gate()
        for value in [1.]*132+[1.5]:
            gate.observe(value)
        self.assertIsNone(gate.first)
        for value in [1.]*64:
            gate.observe(value)
        self.assertEqual(gate.first,136)

    def test_zero_and_one(self):
        values=np.array([2.]*132+[2.45]+[1.]*40)
        first,margins=b.bg.evaluate(values)
        self.assertIsNone(first)
        self.assertEqual((margins>0).sum(),1)
        with self.assertRaises(ValueError):
            b.bg.Gate().observe(float('nan'))

    def test_bayesian(self):
        loss=np.random.default_rng(4).uniform(.1,8,(54,3))
        prior=[.4,.3,.3]
        table=np.full((3,3),b.HAZARD/2)
        np.fill_diagonal(table,1-b.HAZARD)
        costs,probs=b.three(loss,prior)
        p=np.array(prior)
        for i,row in enumerate(loss):
            np.testing.assert_allclose(p,probs[i],atol=1e-13)
            new=p*np.exp2(-row)
            self.assertAlmostEqual(costs[i],-math.log2(new.sum()),places=12)
            p=(new/new.sum())@table
        loss[17:]+=3
        alt,weights=b.three(loss,prior)
        np.testing.assert_array_equal(alt[:17],costs[:17])
        np.testing.assert_array_equal(weights[:18],probs[:18])

    def test_duplicate(self):
        for parent in (0,1):
            weights=b.split_prior(.73,parent)
            self.assertAlmostEqual(sum(weights),1.)
            self.assertEqual(weights[2],weights[parent])
            self.assertAlmostEqual(np.dot(weights,[.2,.9,[.2,.9][parent]]),.27*.2+.73*.9)

    def test_trace_includes_triggering_observation(self):
        rng=np.random.default_rng(42)
        pre=torch.tensor(rng.uniform(.1,5,(7,128,2)),dtype=torch.float32)
        post=torch.tensor(rng.uniform(.1,5,(3,128,3)),dtype=torch.float32)
        post[0,:,2]=post[0,:,1]
        post[0,:,0]=10.
        choices=[0]*7+[2]+post[1:].double().sum(1).argmin(1).tolist()
        trace=b.trace(list(pre),list(post),choices,1)
        ref=b.st.make_trace(pre,choices[:7])
        for k in ('routed','live','saved','choice'):
            np.testing.assert_array_equal(trace[k][:7],ref[k])
        self.assertEqual(trace['choice'][7],2)
