import unittest

import torch
from torch.nn import functional as F
import branch_bridge as br
import branch_tree
from story_normalized import Reader


def create(arm,index):
    torch.manual_seed(213)
    return br.install(branch_tree.install(Reader('Tree'),'Key'),arm,index)


class TestBridge(unittest.TestCase):
    def test_construction(self):
        for arm in br.ARMS:
            for j in (1,4):
                m=create(arm,j)
                self.assertEqual(sum(p.numel() for p in m.parameters()),3215872)
                self.assertEqual([getattr(layer,'prior',None) for layer in m.layers],
                                 [(1 if arm=='Narrow' else 4) if i==j or arm=='Local4' else None
                                  for i in (1,2,3,4)])
                self.assertTrue(all(len(x.qkv._forward_hooks)==1 for x in m.layers))

    def test_direct_layer(self):
        block=create('Bridge',2).layers[1]
        x=torch.randn(1,768,256,requires_grad=True)
        out=block(x,'tree')
        q,k,v=block.qkv(block.norm1(x)).unflatten(-1,(4,3,64)).transpose(1,2).unbind(3)
        p=torch.arange(768)
        legal=(p[:,None]>=p[None,:]) & ((p[:,None]//128-p[None,:]//128)<=4)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=legal).transpose(1,2).flatten(2)
        y=x+block.out(y)
        y=y+block.down(F.gelu(block.up(block.norm2(y)),approximate='tanh'))
        torch.testing.assert_close(out,y,rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(torch.autograd.grad(out.sum(),x)[0],
                                   torch.autograd.grad(y.sum(),x)[0],rtol=2e-5,atol=2e-5)

    @torch.no_grad()
    def test_erasure(self):
        for a in br.ARMS:
            m=create(a,3)
            x=torch.randint(0,256,(1,768))
            z=m(x)
            self.assertEqual(torch.equal(m(x,erase=True),z),a=='Local4')
            x[:,366:]=(x[:,366:]+27)%256
            self.assertTrue(torch.equal(z[:,:366],m(x)[:,:366]))

    def test_readjudicate_reference(self):
        base=br.VERDICT(dict(Dense=dict(bpb=2.,seconds=10.),Key=dict(bpb=1.,seconds=7.)),3.)
        result=br.with_reference(base,dict(Bridge=dict(bpb=1.5,seconds=6.)),3.)
        self.assertTrue(result['Bridge']['fast'])
        self.assertEqual(result['Dense'],base['Dense'])
        self.assertEqual(result['Key'],base['Key'])

    def test_lanes(self):
        costs=[br.layout(a,8192) for a in br.ARMS]
        self.assertLess(costs[0]['causal'],costs[1]['causal'])
        self.assertLess(costs[1]['causal'],costs[2]['causal'])
        for x in costs:
            self.assertLess(x['causal'],x['rectangle'])
            self.assertLess(x['rectangle'],4*8192**2//8)


if __name__=='__main__':
    unittest.main()
