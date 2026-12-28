"""F140. Causal wake-up, past emissions, release timing and prefix catch-up."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import sparse_return as sr


class Second(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.nets = [sr.job.te.Model(200,0,s).eval() for s in (2702,2703)]
        cls.row = torch.arange(129)%26 + 97

    def test_does_not_reroute_an_early_invitation(self):
        earlier = sr.forecast(self.nets,self.row,1,0,'Invite')
        later = sr.forecast(self.nets,self.row,1,0,'Second',0.)
        np.testing.assert_array_equal(earlier[0],later[0])
        self.assertEqual(earlier[1],later[1])

    def test_does_not_call_skipped_reader(self):
        with patch.object(self.nets[1].embed, 'forward', side_effect=AssertionError):
            _, code = sr.forecast(self.nets,self.row,0,100,'Second',100.)
        self.assertEqual(code,(1,0,0))

    def test_paid_catchup_only_after_observation(self):
        earlier,_ = sr.forecast(self.nets,self.row,0,100.,'Invite')
        with patch.object(self.nets[1].embed,'forward',wraps=self.nets[1].embed.forward) as emb:
            actual,code = sr.forecast(self.nets,self.row,0,100.,'Second',0.)
        np.testing.assert_array_equal(earlier[:32],actual[:32])
        self.assertEqual(code[0],3)
        sizes = [len(args[0][0][0]) for args in emb.call_args_list]
        self.assertEqual(sizes[0],64)
        self.assertTrue(all(x==1 for x in sizes[1:]))
        self.assertEqual(sum(sizes),64+(64 if code[2]==1 else code[1]))
        diff = self.row.clone()
        diff[65:] = 33
        alternative,_ = sr.forecast(self.nets,diff,0,100.,'Second',0.)
        np.testing.assert_array_equal(actual[:32],alternative[:32])

    def test_agreement_starts_at_65(self):
        _,code = sr.forecast([self.nets[0]]*2,self.row,1,100.,'Second',0.)
        self.assertEqual(code, (3,64,2))

    def test_no_timing_leak_into_draws(self):
        idx = sr.indices(2,70,True)
        self.assertFalse(np.array_equal(idx,sr.indices(2,70)))
        np.testing.assert_array_equal(idx[:8],sr.indices(2,93,True)[:8])
        np.testing.assert_array_equal(idx[:8]//32,np.arange(2,10))
