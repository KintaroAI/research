import unittest
import torch
import tiny_experts as te


class TestGrouping(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_equal_start(self):
        dense=te.Model(200,0)
        refs=[]
        for width in [1,10,100]:
            model=te.Model(2000,width)
            refs.append(te.model_hash(model))
            for name,p in model.named_parameters():
                if not name.startswith('mid.ff'):
                    self.assertTrue(torch.equal(p,dense.state_dict()[name]),name)
        self.assertEqual(len(set(refs)),1)

    def test_masks_gradient_and_override(self):
        x=torch.randn(1,1,te.D)
        for width in [1,10,100]:
            ff=te.Competitive(2000,width)
            h,route=ff.activate(x)
            self.assertEqual(route.numel(),te.ACTIVE//width)
            expected=torch.nn.functional.gelu(ff.up(x)).reshape(-1,width)
            best=expected.square().sum(1).argsort(descending=True)[:te.ACTIVE//width]
            self.assertEqual(set(route.flatten().tolist()),set(best.tolist()))
            self.assertTrue(torch.allclose(h.square().sum(),torch.tensor(float(te.ACTIVE))))
            h.sum().backward()
            inactive=ff.up.weight.grad.reshape(-1,width*te.D).abs().sum(1)==0
            self.assertEqual(set((~inactive).nonzero().flatten().tolist()),set(best.tolist()))
            self.assertTrue(torch.equal(ff.activate(x,route)[0],h))

    def test_wide(self):
        starts=[]
        for _,bank,width in te.configs('wide'):
            m=te.Model(bank,width)
            starts.append(te.model_hash(m))
            x=torch.randn(1,1,te.D)
            a,route=m.mid.ff.activate(x)
            self.assertEqual(int((a!=0).sum()),200)
            self.assertEqual(route.numel()*width,200)
            a.sum().backward()
            grad=m.mid.ff.down.weight.grad
            self.assertIsNone(grad)
            self.assertEqual(int((m.mid.ff.up.weight.grad.abs().sum(dim=1)>0).sum()),200)
            ids=torch.arange(16).view(1,-1)
            r1=m(ids)[0]
            ids[:,10:]+=20
            self.assertTrue(torch.equal(r1[:,:10],m(ids)[0][:,:10]))
        self.assertEqual(len(set(starts)),1)

    def test_no_lookahead(self):
        m=te.Model(2000,10)
        x=torch.arange(48).view(1,-1)
        a,r=m(x)
        x[:,24:]+=100
        b,s=m(x)
        self.assertTrue(torch.equal(a[:,:24],b[:,:24]))
        self.assertTrue(torch.equal(r[:,:24],s[:,:24]))

    def test_streams(self):
        n=(te.BATCH*2+2)*te.T+23
        a=te.starts(n,3,17)
        self.assertTrue(torch.equal(a,te.starts(n,3,17)))
        self.assertEqual(a.flatten()[:n//te.T].unique().numel(),n//te.T)
        self.assertEqual(int(a.min()),0)
        self.assertLess(int(a.max())+te.T,n)

    def test_data(self):
        train,probe,meta=te.read_data('cpu')
        self.assertEqual(meta['A']['train_bytes'],1003854)
        for k in ['A','B']:
            self.assertEqual(probe[k].shape,(512,129))
            self.assertTrue(torch.equal(probe[k][:-1,-1],probe[k][1:,0]))
            self.assertNotEqual(train[k][:te.EVAL].long().tolist(),probe[k][:,:-1].flatten().tolist())
            self.assertNotIn(bytes(probe[k][:,:-1].flatten().tolist()),train[k].numpy().tobytes())

    def test_traffic(self):
        r=te.traffic(torch.tensor([0,1,1,0]))
        self.assertEqual(r['seen'],.5)
        self.assertAlmostEqual(r['effective'],.5)
        self.assertEqual(r['top_share'],.5)


if __name__=='__main__':
    unittest.main()
