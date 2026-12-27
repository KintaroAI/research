import unittest
import numpy as np
import torch
import memory_alarm as m


class TestAlarm(unittest.TestCase):
    def test_hold_and_causality(self):
        x=np.zeros(4096)
        self.assertIsNone(m.audit_signal(x))
        for hit in range(2049,2066):
            net=torch.nn.Linear(1,1,bias=False)
            a=m.Monitor()
            y=x.copy()
            y[hit-1:]=1.
            for t,v in enumerate(y[:hit+10],1):
                net.weight.data.fill_(t)
                a.tick((float(v),0.),net)
            first=a.alarms[0].first
            self.assertEqual(first,m.audit_signal(y))
            self.assertEqual(first['step'],hit)
            self.assertTrue(4<=hit-first['saved']<=19)
            self.assertEqual(a.saved['raw']['weight'].item(),first['saved'])
            self.assertNotIn('excess',a.saved)
            self.assertEqual(len(a.recent),2)

    def test_expected_surprise(self):
        logits=torch.zeros((2,5,256))
        bits,gap=m.signals(logits,torch.tensor(8*np.log(2)))
        self.assertAlmostEqual(bits,8.)
        self.assertAlmostEqual(gap,0.,places=5)

    def test_numerical_update(self):
        torch.set_num_threads(2)
        a,b=[m.te.Model(200,0) for _ in range(2)]
        opts=[torch.optim.AdamW(net.parameters(),betas=(.9,.99),weight_decay=0) for net in (a,b)]
        seq=torch.arange(129).view(1,-1)
        m.update(a,opts[0],seq,31)
        m.te.train_step(b,opts[1],seq,31)
        self.assertEqual(m.te.model_hash(a),m.te.model_hash(b))
