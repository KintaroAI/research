import unittest
import numpy as np
import torch
import short_returns as st


class Returns(unittest.TestCase):
    def test_stopping(self):
        y=np.array([0,1])
        self.assertTrue(st.fail_fast(np.array([.25,.25]),np.zeros(2),y))
        self.assertFalse(st.fail_fast(np.array([.2499,.25]),np.zeros(2),y))

    def test_switches(self):
        x=np.array([1,1,0,0,0,1,0,0])
        r=st.summarize(dict(choice=x,best=x,routed=np.ones(8)),'SG','SSGGSSGG')
        self.assertEqual(r['choice']['lag'],[0,0,1,0])
        self.assertEqual(r['choice']['at_boundary'],2)
        self.assertEqual(r['choice']['within'],1)
        self.assertEqual(r['choice']['wrong'],1)

    def test_forced(self):
        torch.set_num_threads(2)
        nets=[st.te.Model(200,0) for _ in range(2)]
        opts=[torch.optim.AdamW(n.parameters(),betas=(.9,.99),weight_decay=0) for n in nets]
        steps=[0,0]
        old=st.te.model_hash(nets[0])
        _,branch=st.fit(nets,opts,steps,torch.arange(129).view(1,-1),1)
        self.assertEqual(branch,1)
        self.assertEqual(steps,[0,1])
        self.assertEqual(st.te.model_hash(nets[0]),old)

    def test_parity_with_winner(self):
        torch.set_num_threads(2)
        pairs=[[st.te.Model(200,0,t) for t in (31,32)] for _ in range(2)]
        result=[]
        for models,method in zip(pairs,[st.fit,st.win.fit]):
            opts=[torch.optim.AdamW(m.parameters(),betas=(.9,.99),weight_decay=0) for m in models]
            _,branch=method(models,opts,[4096,0],torch.arange(129).view(1,-1))
            result.append([branch]+[st.te.model_hash(m) for m in models])
        self.assertEqual(*result)
