import unittest
import torch
import continue_private as c


class TestRun(unittest.TestCase):
    def test_stop(self):
        self.assertIsNone(c.stop_reason(4096, .23, None, .25))
        self.assertIsNone(c.stop_reason(8192, .25, None, .22))
        self.assertEqual(c.stop_reason(8192, .225, None, .22), 'insufficient progress')
        self.assertEqual(c.stop_reason(4096, .25, 'Rank11', .14), 'quality and size passed')
        self.assertEqual(c.stop_reason(32768, .20, None, .14), 'limit')

    def test_resume(self):
        torch.set_num_threads(2)
        parent = c.te.Model(2000,1)
        for rank in (0,11):
            arm = dict(rank=rank)
            branch = c.pp.fork(parent, rank)
            opt = torch.optim.AdamW(c.pp.additional(branch).values())
            batch = torch.arange(64).view(2,32)
            c.te.train_step(branch, opt, batch, 1)
            c.reload_test(branch, opt, parent, arm, 1, batch, 'cpu')

    def test_schedule(self):
        order = c.batches(77748329)
        self.assertEqual(order.shape, (32768,16))
        self.assertTrue((order % 128 == 0).all())
        self.assertLess(int(order.max())+128, 77748329)
