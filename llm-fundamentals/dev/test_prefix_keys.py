"""CPU-only checks with synthetic byte rows."""
import unittest

import torch
import numpy as np
import prefix_keys as study


class TestPrefixKeys(unittest.TestCase):
    def test_priority(self):
        for length in (256,384,1024,2048,4224):
            x = torch.randint(0,128,(3,length),generator=torch.Generator().manual_seed(812))
            rank = study.RANKS(length,x.device).clone()
            for arm,(_,start) in study.RESERVED.items():
                z = study.select(x,arm)
                self.assertTrue(torch.equal(z,study.oracle(x,arm)))
                for key in range(start,start+4):
                    self.assertTrue(((z[:,2:]==key).sum((2,3))==1).all())
            self.assertTrue(torch.equal(rank,study.RANKS(length,x.device)))

    def test_explicit(self):
        torch.manual_seed(162)
        model = study.landmarks.Reader('Dense').eval().double()
        x = torch.randint(0,128,(1,640))
        y = x.clone()
        y[:,267:] = 65
        for arm in study.ARMS:
            predicted = study.forward(model,x,arm)
            exact = study.explicit(model,x,arm)
            self.assertLess(float((predicted-exact).abs().max()),1e-7)
            self.assertTrue(torch.equal(predicted[:,:267],study.forward(model,y,arm)[:,:267]))

    def test_decision(self):
        full = np.ones(256)
        loss = dict(Full=full,Prefix=full+.04,Middle=full+.12,Capitals=full+.1,PrefixRandom=full+.04)
        hits = dict(Prefix=np.ones(512,dtype=bool),PrefixRandom=np.zeros(512,dtype=bool))
        fits = {k:dict(stats=[dict(both=v)]*4) for k,v in [('Full',100),('Prefix',75)]}
        decision = study.decisions(fits,loss,hits)
        self.assertTrue(decision['ordinary'] and decision['names'])
        loss['Middle'] = full+.04
        self.assertFalse(study.decisions(fits,loss,hits)['ordinary'])


if __name__ == '__main__':
    unittest.main()
