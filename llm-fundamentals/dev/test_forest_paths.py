import unittest

import numpy as np
import torch

import audit236
import path_attention as path


class Tests(unittest.TestCase):
    def test_route(self):
        gen = torch.Generator().manual_seed(236)
        z = torch.randn(2,4096,4,3,64,generator=gen)
        positions = [2047,3903]
        known = [(127,4),(256,3)]
        bank = path.Archive(z,[0,1],positions)
        count = {}
        for policy in path.POLICIES:
            y,a,l = bank.read(policy,known if policy=='Given' else None)
            count[policy] = (l>=0).sum(1)
            for j,q in enumerate(positions):
                r = slice(4*j,4*j+4)
                oracle = audit236.direct(z[j].numpy(),q,a[r].numpy(),l[r].numpy())
                np.testing.assert_allclose(y[j],oracle,rtol=0,atol=1e-6)
                if policy=='Given':
                    p,n = known[j]
                    for k in range(p,p+n):
                        self.assertTrue(((a[r]==k)&(l[r]==0)).any(1).all())
        self.assertTrue(torch.equal(count['Key32'],count['Shift']))

    def test_every_partition(self):
        for q in range(0,8192,128):
            a,l = path.ranges(q)
            audit236.check_cover(a,l,q)
            if q>=1024:
                a,l = path.provided(q,126,4)
                self.assertTrue((audit236.check_cover(a,l,q)[126:130]==1).all())

    @torch.inference_mode()
    def test_last_layer(self):
        import forest_paths as study
        from story_normalized import Reader
        torch.manual_seed(236)
        model = study.tree.install(Reader('Dense').eval(),'Recent')
        tokens = torch.randint(256,(2,2048))
        ids,q = [0,1],[1511,1998]
        bank,x,_ = study.setup_bank(model,tokens,ids,q)
        data = {a:v for a,v,*_ in study.per_query(model,x,bank,[(99,3),(552,4)])}
        torch.testing.assert_close(data['Base'],model(tokens)[ids,q],atol=1e-5,rtol=1e-5)
        model.layers[-1].forward = study.MethodType(study.tree.fold.crossed.Layer.forward,model.layers[-1])
        torch.testing.assert_close(data['Full'],model(tokens)[ids,q],atol=1e-5,rtol=1e-5)

    def test_no_peek(self):
        gen = torch.Generator().manual_seed(12)
        z = torch.randn(1,4096,4,3,64,generator=gen)
        bank = path.Archive(z,[0],[2765])
        z[:,2766:] += 3
        edited = path.Archive(z,[0],[2765])
        for policy in path.POLICIES:
            self.assertTrue(torch.equal(bank.read(policy,[(91,4)])[0],
                                        edited.read(policy,[(91,4)])[0]))


if __name__=='__main__':
    unittest.main()
