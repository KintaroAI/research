"""CPU checks of F320 teacher isolation and decision boundaries."""
import unittest
import torch
from subword_codec import Codec
from subword_tree import Tree
import subword_tworeaders as task


class DualRead(unittest.TestCase):
    def test_decision(self):
        task.controls()

    def test_teacher(self):
        teacher = Codec('Mean')
        with self.assertRaises(AssertionError):
            task.snapshot(teacher)
        teacher.eval().requires_grad_(False)
        h = task.snapshot(teacher)
        teacher.base.rot[0,1,0].add_(.1)
        self.assertNotEqual(h,task.snapshot(teacher))

    def test_backward(self):
        x = torch.arange(128).reshape(2,64)
        teacher = Codec('Mean').eval().requires_grad_(False)
        begin = task.snapshot(teacher)
        model = Tree('Mean')
        primary,*terms = task.augmented(teacher)(model,x)
        self.assertEqual(len(terms),6)
        cost = sum(terms[:4])/4+.5*terms[4]+.25*terms[5]
        torch.testing.assert_close(primary,cost)
        terms[-1].backward()
        self.assertIsNone(model.levels.grad)
        self.assertIsNone(model.queries.grad)
        self.assertGreater(float(model.positions.grad.norm()),0.)
        self.assertEqual(begin,task.snapshot(teacher))

    def test_zero_margin(self):
        self.assertFalse(task.screens(7808,5239,1000,205,2311,307,True)['tokens'])
        self.assertTrue(task.screens(7808,5239,1001,205,2311,307,True)['tokens'])


if __name__=='__main__':
    unittest.main()
