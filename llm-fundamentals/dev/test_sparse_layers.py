import unittest
import torch

import sparse_layers as study


class LayerTest(unittest.TestCase):
    @torch.inference_mode()
    def test_masks(self):
        torch.manual_seed(164)
        m = study.landmarks.Reader('Dense').double().eval()
        x = torch.randint(0,128,(1,384))
        scores = []
        for p in study.PATTERNS:
            y = study.forward(m,x,p)
            self.assertLess(float((y-study.explicit(m,x,p)).abs().max()),1e-7)
            if scores:
                torch.testing.assert_close(y[:,:256],scores[0][:,:256],atol=1e-10,rtol=0)
            scores.append(y)
        self.assertTrue(torch.equal(scores[0],m(x)))
        self.assertTrue(torch.equal(scores[-1],study.landmarks.forward(m,x,'Capitals')))
        self.assertEqual(len({float(z[0,-1,0]) for z in scores}),16)

    def test_layer_order(self):
        obs={p:dict(bpb=1+(p[2]=='C'),both=[100,10]) for p in study.PATTERNS}
        obs['CCFC']['both'][0]=74
        result=study.decisions(obs)
        self.assertEqual([e['mean'] for e in result['effects']],[0,0,1,0])
        self.assertEqual(len(result['eligible']),7)
        self.assertNotIn('CCFC',result['eligible'])


if __name__=='__main__':
    unittest.main()
