import unittest
import torch
from crossed import Reader
from latent_codec import init,lower,upper


class Messages(unittest.TestCase):
    def setUp(self):
        self.x=torch.randn(12,8,256)

    def test_split(self):
        model=Reader('Dense')
        x=torch.randint(256,(2,128))
        torch.testing.assert_close(upper(model,lower(model,x)),model(x)[:,7::8])

    def test_no_context(self):
        m=init('Ordered')
        a=m.encode(self.x)
        self.assertEqual(a.shape,(12,256))
        torch.testing.assert_close(m.decoder(a.clone().detach()),m(self.x))
        torch.testing.assert_close(m.decoder(a.flip(0)),m(self.x).flip(0))
        with self.assertRaises(ValueError):
            m.decoder(self.x)

    def test_identical(self):
        a,b,c=map(init,('Mean','Set','Ordered'))
        for n,t in a.state_dict().items():
            self.assertTrue(torch.equal(t,b.state_dict()[n]) and torch.equal(t,c.state_dict()[n]))
        for n,t in b.state_dict().items():
            self.assertTrue(torch.equal(t,c.state_dict()[n]))

    def test_order_and_gradient(self):
        for kind in ('Mean','Set','Ordered'):
            m=init(kind)
            a,b=m.encode(self.x),m.encode(self.x.flip(1))
            if kind=='Ordered':
                self.assertGreater(float((a-b).abs().max().detach()),1e-4)
            else:
                torch.testing.assert_close(a,b,atol=2e-6,rtol=0)
            m(self.x).square().mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))


if __name__=='__main__':
    unittest.main()
