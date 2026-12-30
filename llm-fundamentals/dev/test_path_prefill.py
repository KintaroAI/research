"""F240. CPU geometry and formula tests plus optional synthetic CUDA tests."""
import unittest
import torch
import numpy as np

import audit240
import key4_kernel as kernel
import path_attention as path


class TestKey4(unittest.TestCase):
    def test_heap(self):
        for length in (1024,2048,4096,8192,16384):
            self.assertEqual(list(audit240.layout(length)),[0]*(length//128))

    def test_invalid(self):
        for length in (0,512,4095):
            with self.assertRaises(ValueError):
                kernel.layout(length)

    def test_correction(self):
        # Detached example with four separate groups and two exact entries.
        rng = np.random.default_rng(240)
        scores = rng.normal(size=(4,8))
        values = rng.normal(size=(4,8,64))
        k = np.r_[scores.mean(1)+np.log(8),rng.normal(size=2)]
        v = np.vstack([values.mean(1),rng.normal(size=(2,64))])
        z = np.logaddexp.reduce(k)
        y = np.exp(k-z)@v
        diff = -np.exp(k[:4]-z)@v[:4]
        weight = -np.exp(k[:4]-z).sum()
        terms, payload = list(k[4:]),list(v[4:])
        for a,u in zip(scores,values):
            while len(a)>1:
                ka,kb = np.split(a,2)
                va,vb = np.split(u,2)
                if kb.mean()>ka.mean():
                    ka,kb,va,vb = kb,ka,vb,va
                terms.append(kb.mean()+np.log(len(kb)))
                payload.append(vb.mean(0))
                a,u = ka,va
            terms.append(a.item())
            payload.append(u[0])
        mass = np.exp(np.asarray(terms)-z)
        diff += mass[2:]@np.asarray(payload[2:])
        weight += mass[2:].sum()
        np.testing.assert_allclose((y+diff)/(1+weight),mass@np.asarray(payload)/mass.sum(),
                                   rtol=1e-10,atol=1e-12)

    @unittest.skipUnless(torch.cuda.is_available(),'synthetic CUDA test')
    @torch.inference_mode()
    def test_module(self):
        from story_normalized import Reader
        torch.manual_seed(240)
        model = Reader('Dense').eval().cuda()
        ids = torch.randint(0,256,(8,2048),device='cuda')
        rows = [896,920,1000,1200,1285,1703,1815,2047]
        bi = list(range(len(rows)))
        baseline = model(ids)
        kernel.install(model,'Recent')
        x,z = path.layers(model,ids)
        y = path.Archive(z,bi,rows).read('Key4')[0]
        ref = path.logits(model,x[bi,rows],y)
        torch.testing.assert_close(kernel.install(model,'Key4')(ids)[bi,rows],ref,
                                   atol=.0001,rtol=0)
        torch.testing.assert_close(kernel.install(model,'Dense')(ids),baseline,atol=0,rtol=0)
        checks = dict(row=[],damage=[])
        audit240.rows(kernel.install(model,'Key4'),ids[:4].reshape(1,8192),checks)
        self.assertLess(max(checks['row']),.001)
        self.assertEqual(len(checks['row']),48)

    @unittest.skipUnless(torch.cuda.is_available(),'synthetic CUDA test')
    @torch.inference_mode()
    def test_synthetic(self):
        from story_normalized import normalize
        torch.manual_seed(240)
        qkv = normalize(torch.randn(2,8192,768,device='cuda')).unflatten(-1,(4,3,64))
        rows = [0,100,639,640,895,896,1023,1200,4095,5008,7098,8191]*2
        bi = [i//12 for i in range(24)]
        ref,_,_ = path.Archive(qkv,bi,rows).read('Key4')
        changed = qkv.clone()
        changed[:,5555:] *= -1
        for warps in (1,2):
            trace = []
            y = kernel.attend(qkv,warps,trace)
            y2 = kernel.attend(changed,warps)
            self.assertEqual(trace[0].shape,((8192-896)*8,4))
            torch.testing.assert_close(y[bi,rows],ref,rtol=0,atol=1e-5)
            torch.testing.assert_close(y[:,:5555],y2[:,:5555],rtol=0,atol=1e-6)
            self.assertGreater((y[:,5555:]-y2[:,5555:]).abs().max().item(),.001)


if __name__=='__main__':
    unittest.main()
