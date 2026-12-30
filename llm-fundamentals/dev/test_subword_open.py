"""CPU tests for F276 ranking and packets."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
import subword_open as tree


class Tests(unittest.TestCase):
    def test_oracle(self):
        tree.oracle()

    def test_series(self):
        x = np.arange(512).reshape(1,2,256)/512-.5
        x = torch.nn.functional.normalize(torch.tensor(x).float(),dim=-1).half().float()
        for b in (16,1):
            raw = tree.pack(x,b)
            want = tree.unpack(raw,b,'cpu').numpy().reshape(1,-1)
            np.testing.assert_array_equal(tree.vectors(raw),want)

    def test_mean(self):
        x = np.array([[1,1],[0,0]])
        np.testing.assert_allclose(tree.centered(x,x),[[2**-.5]*2,[-2**-.5]*2])

    def test_weighted(self):
        q = np.arange(8).repeat(16).reshape(-1,16)
        p = np.repeat(q,4,axis=1)[::-1]
        got = tree.weighted(q,p,np.arange(8))
        np.testing.assert_array_equal(got,np.zeros_like(got))
        np.testing.assert_array_equal(tree.weighted(q,p[::-1],np.arange(8)),
                                      np.stack([np.eye(4)]*2))

    def test_fidelity(self):
        a = np.zeros((4,16),int)
        b = a.copy()
        b[0,3:5] = 1
        self.assertEqual(tree.fidelity(a,b),dict(token=62/64,leaf=7/8,exact=3/4))

    def test_store(self):
        with tempfile.TemporaryDirectory() as d:
            sample = dict(v=np.eye(4))
            x = tree.store(Path(d),'item',sample,False)
            self.assertEqual(tree.store(Path(d),'item',sample,True),x)
            with self.assertRaises(AssertionError):
                tree.store(Path(d),'item',dict(v=np.zeros((4,4))),True)


if __name__=='__main__':
    unittest.main()
