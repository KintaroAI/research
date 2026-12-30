"""CPU channel tests, including both ends of the 12-bit alphabet."""
import unittest

import numpy as np
import torch

from subword_codec import ARMS, Codec, objective, pack, payload, restore, unpack
from subword_slots import collapsed


class ChannelTests(unittest.TestCase):
    def test_bits(self):
        ids = np.array([[0,0],[1,0],[0,1],[4095,4095],[123,456]])
        raw = pack(ids)
        self.assertEqual(raw[:4].tolist(),[[0,0,0],[1,0,0],[0,16,0],[255,255,255]])
        np.testing.assert_array_equal(unpack(raw),ids)
        with self.assertRaises(AssertionError):
            pack(ids+1)
        v = np.random.default_rng(8).normal(size=(2,2,256)).astype('<f2').astype('f4')
        np.testing.assert_array_equal(restore(payload(v),'cpu').numpy(),v)

    def test_wire(self):
        ids = torch.arange(32).reshape(4,8)
        for name in ARMS:
            torch.manual_seed(2591)
            model = Codec(name)
            msg = model.encode(ids)
            q = restore(payload(msg.detach().numpy()),'cpu')
            y = model.decode(q)
            self.assertTrue(torch.equal(y,model(ids)[0]))
            self.assertTrue(torch.equal(y[:1],model.decode(q[:1].expand(4,*q.shape[1:]))[:1]))
            objective(model,ids)[0].backward()
            self.assertGreater(model.positions.grad.norm().item(),0)
            self.assertGreater(model.base.table.weight.grad[:10000].norm().item(),0)

    def test_stop(self):
        self.assertTrue(collapsed(dict(top=1,acc=.3,shuffle=.3)))
        self.assertFalse(collapsed(dict(top=.95,acc=.3,shuffle=.3)))
        self.assertFalse(collapsed(dict(top=.99,acc=.3,shuffle=.28)))


if __name__=='__main__':
    unittest.main()
