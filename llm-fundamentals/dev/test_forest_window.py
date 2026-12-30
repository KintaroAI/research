import unittest

import numpy as np
import torch

import forest_window as test


class Windows(unittest.TestCase):
    def test_partitions(self):
        with test.policies():
            for arm in test.ARMS:
                self.assertEqual(test.check_layout(62,arm),62)
            sizes = [test.tree.work(8192,a)['legal'] for a in test.ARMS]
            self.assertEqual(sizes[0],sizes[1])
            self.assertGreater(sizes[1],sizes[2])

    def test_rows(self):
        qkv = torch.randn((1,128*17,2,3,4),dtype=torch.double,
                          generator=torch.Generator().manual_seed(234))
        with test.policies():
            for arm in test.ARMS:
                for w in (1,4):
                    y = test.tree.attend(qkv,w,arm)
                    for i in (113,1171,2131):
                        ref = test.audit234.direct_row(qkv[0].numpy(),w,arm,i)
                        np.testing.assert_allclose(y[0,i],ref,rtol=0,atol=1e-12)

    def test_coverage(self):
        row = dict(pair=['Tim','Sam'],target=4096,first=1536)
        self.assertTrue(test.status(row)['outside'])
        self.assertTrue(test.status(row)['pooled'])
        self.assertFalse(test.status(row)['single_first'])
        row['first'] = 3680
        self.assertFalse(test.status(row)['outside'])
        self.assertTrue(test.status(row)['single'])


if __name__=='__main__':
    unittest.main()
