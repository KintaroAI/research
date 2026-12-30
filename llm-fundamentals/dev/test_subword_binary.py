import unittest

import numpy as np
import torch

from audit270 import decision,stop
from subword_binary import channel,pack,schedule,swap,unpack


class RootTest(unittest.TestCase):
    def test_hard(self):
        x = np.arange(65536,dtype='<u2').view('<f2').astype('f4')
        x[~np.isfinite(x)|(abs(x)>1)]=0
        t = torch.tensor(x.reshape(128,2,256),requires_grad=True)
        for bits in (1,2):
            wire = pack(t.detach(),bits)
            target = unpack(wire,bits,'cpu')
            output = channel(t,bits,1.)
            self.assertTrue(torch.equal(target,output))
            self.assertTrue(torch.equal(channel(t,bits,0.),t))
            g, = torch.autograd.grad(output.sum(),t)
            self.assertTrue(torch.equal(torch.ones_like(t),g))

    def test_replacement(self):
        wire = np.arange(256,dtype='u1').reshape(4,64)
        a = swap(wire,1)
        np.testing.assert_array_equal(a[:,:32],wire[:,:32])
        np.testing.assert_array_equal(a[:,32:],np.roll(wire,2,axis=0)[:,32:])

    def test_rates(self):
        a,b,c = schedule('Sign',128)
        x,y,z = schedule('Ramp',128)
        self.assertTrue(np.all(c==1) and z[0]<.001 and z[4999]==.5 and z[9999]==1)
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(b,y)

    def test_guard(self):
        bad = dict(acc=.075,donor=.01,leaf=.98)
        good = dict(bad,acc=.8)
        self.assertTrue(stop({'15000':bad,'20000':bad}))
        self.assertFalse(stop({'15000':bad,'20000':good}))
        a = dict(acc=.94,shuffle=.01,bytes=64)
        self.assertEqual(decision(dict(Sign=a,Ramp=a),.98),'success')
        a['bytes']=128
        self.assertEqual(decision(dict(Sign=a,Ramp=a),.98),'negative')


if __name__=='__main__':
    unittest.main()
