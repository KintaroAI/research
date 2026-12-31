"""Check the QKV layout and preservation of every unrelated parameter."""
import unittest
import torch

from recsa_lock import rows,prepare,check
from subword_model import Reader
from test_recsa_address import CheckAddress


class TestProtection(unittest.TestCase):
    def test_layout(self):
        mask = rows(torch.empty(768,256)).reshape(3,4,64)
        self.assertTrue(mask[:2,0].all())
        self.assertFalse(mask[2].any())
        self.assertFalse(mask[:,1:].any())
        self.assertEqual(int(mask.sum())*256,32768)

    def test_protect(self):
        model = Reader()
        before = {k:p.clone() for k,p in model.state_dict().items()}
        opt = prepare(model)
        opt.param_groups[0]['lr'] = 1.e-4
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            model.layers[3].qkv.weight.sum().backward()
            opt.step()
            self.assertEqual(check(model,before,opt),32768)
        with torch.no_grad():
            model.table.weight[0,0] += .1
        with self.assertRaises(AssertionError):
            check(model,before,opt)


if __name__=='__main__':
    unittest.main()
