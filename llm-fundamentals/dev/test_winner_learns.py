import unittest
import torch
import numpy as np
import winner_learns as w


class Check(unittest.TestCase):
    def test_tie_and_freeze(self):
        torch.set_num_threads(2)
        nets=[w.te.Model(200,0) for _ in range(2)]
        opts=[torch.optim.AdamW(n.parameters(),betas=(.9,.99),weight_decay=0) for n in nets]
        steps=[0,0]
        before=w.te.model_hash(nets[0])
        x=torch.arange(129).view(1,-1)
        raw,win=w.fit(nets,opts,steps,x)
        self.assertTrue(torch.equal(raw[:,0],raw[:,1]))
        self.assertEqual(win,0)
        self.assertEqual(steps,[1,0])
        self.assertNotEqual(w.te.model_hash(nets[0]),before)
        self.assertEqual(w.te.model_hash(nets[1]),before)
        self.assertFalse(opts[1].state)

    def test_gate(self):
        x=dict(keep=2.,routed=1.95)
        row=dict(first8=x,second8=x,both=x,probes={'430':dict(S=x),'747':dict(G=x)})
        self.assertTrue(w.choose(row,dict(all=x))['passed'])
        self.assertFalse(w.choose(row,dict(all=dict(keep=2,routed=2.04)))['passed'])

    def test_prefix(self):
        x=np.random.default_rng(2).random((7,128,2))
        early=w.scores(x[:3])
        for k,v in w.scores(x).items():
            np.testing.assert_array_equal(v[:384],early[k])

    def test_traffic(self):
        self.assertEqual(w.traffic(np.array([1,0,1,1,1,0])),dict(saved=4,live=2,switches=3))
