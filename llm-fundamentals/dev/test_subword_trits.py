"""CPU fixtures, also used by the F280 GPU preflight on disposable tensors."""
import unittest

import numpy as np
import torch

import audit280 as audit
import trit_wire as wire


def edge(name,device):
    values = np.arange(65536,dtype='<u2').view('<f2').astype('f4')
    values[~np.isfinite(values)|(np.abs(values)>1)] = 0
    x = values.reshape(-1,2,256)
    x[0] = 0
    ties = np.array([-.6,.6] if name=='Trit' else [-1.,0.,1.],dtype='f4')/16
    x = np.concatenate((x,np.resize(np.repeat(ties,2),(1,2,256))))
    t = torch.tensor(x,device=device,requires_grad=True)
    packet = wire.pack(t,name)
    np.testing.assert_array_equal(packet,audit.pack_reference(x,name))
    np.testing.assert_array_equal(wire.fields(packet,name),audit.digits(packet,name))
    output = wire.channel(t,name)
    assert torch.equal(output,wire.unpack(packet,name,device))
    np.testing.assert_array_equal(output.detach().cpu().numpy(),audit.unpack_reference(packet,name))
    if name=='Trit':
        assert not output[0].any() and packet[0,-1]==4
        for index,bad in [(0,243),(-1,9)]:
            q = packet.copy()
            q[0,index] = bad
            try:
                wire.fields(q,name)
            except ValueError:
                pass
            else:
                raise AssertionError('invalid Trit packet accepted')
    else:
        # Sign ties take +2, odd-index ties at zero take +1.
        np.testing.assert_array_equal(wire.fields(packet,name)[0,0,:2],[1,2])
    v = torch.arange(256,device=device,dtype=t.dtype).expand_as(output)
    g, = torch.autograd.grad(output,t,grad_outputs=v)
    assert torch.equal(g,v)


class CompactTests(unittest.TestCase):
    def test_edge(self):
        for name in wire.SIZES:
            edge(name,'cpu')

    def test_all_bytes_and_slots(self):
        for name,width in wire.SIZES.items():
            n = 243 if name=='Trit' else 256
            p = np.tile(np.arange(n,dtype='u1')[:,None],(1,width))
            if name=='Trit':
                p[:,-1] %= 9
            p = np.vstack([p,p[::-1]])
            c = audit.digits(p,name)
            np.testing.assert_array_equal(wire.pack_fields(c,name),p)
            np.testing.assert_array_equal(wire.fields(p,name),c)
            for j in (0,1):
                changed = wire.swap(p,name,j)
                new = audit.digits(changed,name)
                np.testing.assert_array_equal(new[:,j],np.roll(c[:,j],n,axis=0))
                np.testing.assert_array_equal(new[:,1-j],c[:,1-j])
                np.testing.assert_array_equal(wire.swap(changed,name,j),p)

    def test_slot_norms(self):
        for name in wire.SIZES:
            # All attainable integer squared norms, including the synthetic Trit zero.
            x = np.zeros((257,2,256),dtype='f4')
            for i in range(257):
                x[i,:,:i] = .25
            p = wire.pack(torch.tensor(x),name)
            u = wire.unpack(p,name,'cpu').numpy()
            np.testing.assert_array_equal(u,audit.unpack_reference(p,name))
            self.assertTrue(np.isfinite(u).all())

    def test_gate(self):
        a = dict(acc=.94,shuffle=.01,bytes=103)
        self.assertTrue(audit.passes(a,.98))
        for bad in [dict(bytes=112),dict(acc=.92),dict(shuffle=.65)]:
            self.assertFalse(audit.passes(a|bad,.98))
        self.assertFalse(audit.passes(a|dict(acc=.899),.90))

    def test_measurement(self):
        ids = np.arange(2048*64).reshape(2048,64)%10000
        for name in wire.SIZES:
            p = wire.pack(torch.ones(2048,2,256)/16,name)
            donor = np.roll(ids,1024,axis=0)
            r = dict(wire=p,pred=ids,cost=np.zeros_like(ids),donor=donor,leaf=ids,
                     unconstrained=ids,replaced=np.stack((ids,donor)))
            a = audit.measure(ids,r,name)
            self.assertEqual((a['constant'],a['entropy'],a['unique']),(512,0,1))
            self.assertEqual(a['replace'],[1.,0.])
            self.assertEqual(a['halves'],[[1.,1.],[0.,0.]])


if __name__=='__main__':
    unittest.main()
