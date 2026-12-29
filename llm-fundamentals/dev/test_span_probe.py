"""CPU geometry and outcome checks for F210."""
import unittest
import numpy as np
import torch
from torch.nn import functional as F
import span_probe as probe


class ProbeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(210)

    def test_disjoint_access(self):
        z=torch.randn(2,1280,2,3,4,dtype=torch.double,requires_grad=True)
        y=probe.far(z)
        n=torch.arange(1280)
        lag=(n[:,None]//128)-(n[None,:]//128)
        mask=(n[:,None]>=n[None,:]) & ((lag<2)|(lag>=6)) & (lag<=8)
        q,k,v=z.transpose(1,2).unbind(3)
        ref=F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).flatten(2)
        torch.testing.assert_close(y,ref,atol=1e-10,rtol=0)
        u=torch.randn_like(y)
        got,=torch.autograd.grad(y,z,u)
        expect,=torch.autograd.grad(ref,z,u)
        torch.testing.assert_close(got,expect,atol=1e-10,rtol=0)
        self.assertEqual(int(mask.sum())+3*probe.slots('All1',1280)//4,probe.slots('Far1',1280))

    def test_models(self):
        model=probe.crossed.Reader('Dense')
        x=torch.randint(256,(1,512))
        with torch.inference_mode():
            ref=model(x)
            for a in probe.ARMS:
                self.assertEqual(len(probe.widths(a)),4)
                pred=probe.install(model,a)(x)
                self.assertLessEqual(probe.slots(a,8192),probe.slots('Dense',8192))
                torch.testing.assert_close(pred[:,:256],ref[:,:256],atol=1e-5,rtol=0)
            self.assertTrue(torch.equal(ref,probe.install(model,'Dense')(x)))

    def test_selection(self):
        records={}
        for s in ('1461','1462'):
            results=records[s]={}
            for a in probe.ARMS:
                wins=100 if a in ('Dense','Wide3','Wide4') else 0
                raw=np.zeros((128,2,2))
                raw[:wins]=np.eye(2)
                results[a]={'medium':{'both':wins},'scores':raw,'text':{'bpb':1}}
        self.assertEqual(probe.compare(records)['choice'],'Wide4')
        self.assertEqual(probe.compare(records)['decision'],'success')
        records['1462']['Far4']=records['1462']['Wide4']
        self.assertEqual(probe.compare(records)['decision'],'negative')
        self.assertEqual(probe.widths('Wide3'),[1,1,4,1])
        self.assertEqual(probe.widths('Far4'),[1,1,1,'far'])


if __name__=='__main__':
    unittest.main()
