"""F128. Test isolation of first exposure, new starts, costs and exact restore."""
import unittest

import numpy as np
import torch

import first_play as f
import verify_first_play as audit


class Starts(unittest.TestCase):
    def test_cold(self):
        for seed in (2702,2703):
            nets,opts,clocks=f.reader(seed)
            self.assertEqual(clocks,[0])
            self.assertFalse(opts[0].state)
            self.assertEqual(f.job.te.model_hash(nets[0]),f.job.te.model_hash(f.reader(seed)[0][0]))
        self.assertNotEqual(*[f.job.te.model_hash(f.reader(seed)[0][0]) for seed in (2702,2703)])

    def test_reject_fragment(self):
        rows=np.random.default_rng(1).integers(0,256,size=(3,1,129),dtype=np.uint8)
        f.separate(*rows)
        rows[2,0,81:]=rows[0,0,:48]
        with self.assertRaises(ValueError):
            f.separate(*rows)

    def test_restore(self):
        f.job.te.configure()
        torch.set_num_threads(1)
        rows=torch.arange(129)
        warm=f.reader(2703)
        raw,_=f.job.step(warm,rows,'Single',None,None)
        audit.sample(audit.Model(200,0,2703),rows[None].numpy(),raw.T,'untrained')
        saved=f.job.model_state(*warm)
        self.assertEqual(audit.fingerprint(saved)['steps'],[1])
        b=f.job.restore(saved,1)
        for _ in range(3):
            np.testing.assert_array_equal(f.job.step(warm,rows,'Single',None,None)[0],
                                          f.job.step(b,rows,'Single',None,None)[0])
        self.assertEqual(f.fingerprint(f.job.model_state(*warm)),f.fingerprint(f.job.model_state(*b)))

    def test_plan(self):
        self.assertEqual(f.SEEDS,audit.SEEDS)
        self.assertEqual(f.PRETRAIN*128,4194304)
        self.assertEqual(f.ARMS,audit.ARMS)
        self.assertEqual(audit.v.points('Fresh'),(0,4068,4324,6116,12260,16384))
