"""F346 CPU schedule, quantizer and paired decision checks."""
import unittest

import numpy as np
import torch

import audit346
from audit266 import pack_reference
import subword_fourbits as task


class Tests(unittest.TestCase):
    def test_forward(self):
        # Exhaust all finite half values in the actual [-1,1] input domain.
        values = np.arange(65536,dtype='<u2').view('<f2')
        raw = values[np.isfinite(values)&(np.abs(values)<=1)]
        x = torch.from_numpy(np.resize(raw,(128,2,256))).float()
        y = task.pack(x,4)
        np.testing.assert_array_equal(y,pack_reference(x.numpy(),4))
        self.assertTrue(torch.equal(task.channel(x),task.unpack(y,4,'cpu')))

    def test_gradient(self):
        x = torch.randn(32,2,256,requires_grad=True)
        seed = torch.randn_like(x)
        (task.channel(x)*seed).sum().backward()
        self.assertTrue(torch.equal(x.grad,seed))

    def test_stream(self):
        source = np.arange(10000,12500,dtype='<u2')
        rows,rates,cfg = task.schedule(source,1017)
        other,check = audit346.draws(source,1017)
        self.assertEqual(cfg,other)
        np.testing.assert_array_equal(rates,check)
        self.assertTrue((np.diff(rows['Plain'].reshape(-1,256),axis=1)==1).all())
        self.assertTrue(((rows['Plain']!=rows['Random']).sum(1)==8).all())

    def test_stop(self):
        weak = dict(acc=.50,donor=.10)
        good = dict(acc=.65,donor=.15)
        self.assertEqual(task.stop({'5000':weak,'10000':weak},10000,False),'weak')
        self.assertEqual(task.stop({'5000':weak,'10000':good},10000,False),'complete')
        self.assertEqual(task.stop({},500,True),'budget')

    def test_gate(self):
        hits = dict(PlainFour=np.ones((16,256),bool),PlainControl=np.ones((16,256),bool))
        train = {k:dict(reason='complete') for k in hits}
        scores = dict(PlainFour=dict(acc=1.,shuffle=.05))
        test = lambda:task.criteria(scores,train,hits,hits['PlainControl'],'Plain')
        self.assertEqual(test()['decision'],'negative')
        hits['PlainControl'][:,:4] = False
        self.assertEqual(test()['decision'],'negative')
        hits['PlainControl'][:,:6] = False
        self.assertEqual(test()['decision'],'success')
        audit346.decision(test(),np.zeros(16),np.full(16,6.),np.full(16,6.),200)
        scores['PlainFour']['shuffle'] = .71
        self.assertEqual(test()['decision'],'negative')
        train['PlainControl']['reason'] = 'budget'
        self.assertEqual(test()['decision'],'inconclusive')


if __name__=='__main__':
    unittest.main()
