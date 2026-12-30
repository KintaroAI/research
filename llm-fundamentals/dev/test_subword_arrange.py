import unittest
import numpy as np
import torch
import arrange_head as task


class TestArrangement(unittest.TestCase):
    def test_boundaries(self):
        ids=np.array([[0,1],[0,2],[3,0],[2,3],[0,4],[0,0]])
        tokens=[b'a',b'\n',b'a\n',b'\nb',b'x\n\ny']
        self.assertEqual(task.eligible(ids,tokens).tolist(),[True,True,True,False,False,True])

    def test_no_crossing(self):
        ids=np.arange(112)[None,:]
        np.testing.assert_array_equal(task.subset(ids)[0,:,0],[0,32,64,96])
        self.assertEqual(task.subset(ids)[0,-1,-1],111)

    def test_orders(self):
        task.controls()

    def test_stage_gradient(self):
        m=task.make('cpu')
        position,links=m.terms(torch.randn(8,4,512))
        position[:,0].sum().backward(retain_graph=True)
        self.assertFalse(m.ff[-1].weight.grad[4:].any())
        links[:,0].sum().backward()
        self.assertTrue(m.ff[-1].weight.grad[4:].any())

    def test_schedule(self):
        rates=task.schedule()
        self.assertEqual(len(rates),4096)
        self.assertEqual(rates.argmax(),127)
        self.assertAlmostEqual(rates[-1],.0001)


if __name__=='__main__':unittest.main()
