"""F241 CPU tests. Synthetic scores, doses and a real four-layer single-pilot forward."""
from collections import defaultdict
from unittest import TestCase, main

import numpy as np
import torch

import audit241
import path_adapt as p
from story_normalized import Reader


class AdaptTests(TestCase):
    def test_decision(self):
        self.assertTrue(all(p.synthetic()))
        self.assertFalse(p.gain_ok(dict(gain=.049,ci=[.01,.10],cost=-.1)))
        self.assertTrue(p.enough(dict(both=96,median=.1),[119,120]))

    def test_page_draws(self):
        source = np.random.default_rng(19).permutation(np.repeat(np.arange(16,48),4))
        idx = p.draw(source)
        self.assertEqual(idx.shape,(5000,128))
        self.assertTrue((source[idx]==np.repeat(np.arange(16,48),4)).all())
        source[0]=48
        with self.assertRaises(AssertionError):
            p.draw(source)

    def test_independent_pair(self):
        scores = np.tile(np.eye(2)-2,(128,1,1))
        damaged = scores.copy()
        damaged[:35] = damaged[:35,::-1]
        draws = p.draw(None)
        pair = p.compare(scores,damaged,draws)
        self.assertEqual(pair['won'],35)
        self.assertTrue(p.gain_ok(pair))
        audit241.paired(scores,damaged,draws,pair)
        pair['lost']+=1
        with self.assertRaises(AssertionError):
            audit241.paired(scores,damaged,draws,pair)

    @torch.inference_mode()
    def test_attention(self):
        torch.manual_seed(241)
        model = p.recent.install(Reader('Dense').eval(),'Recent')
        rows = [dict(first=90,target=1467,pair=['Tom','Sam']),
                dict(first=270,target=1920,pair=['Sara','Rose'])]
        tokens = torch.randint(1,256,(8,2048))
        batch,positions,hints,_ = p.search.requests(rows)
        labels = tokens[batch,np.asarray(positions)+1]
        costs = {a:defaultdict(int) for a in p.ARMS}
        checks = defaultdict(list)
        result = p.forward(model,tokens,batch,positions,stats=(hints,costs),checks=checks)
        p.edit_checks(model,tokens,batch,positions,labels,result,checks)
        for k in ('dots','padded','splits'):
            self.assertEqual(costs['Shift4'][k],costs['Key4'][k])
        self.assertLess(max(checks['row']),.001)
        self.assertLess(max(checks['masked']),.00001)
        self.assertGreater(min(checks['visible']),.001)
        for a,native in p.NATIVE.items():
            ref = p.recent.install(model,native)(tokens)[batch,positions]
            torch.testing.assert_close(result[a],ref,atol=.001,rtol=0)


if __name__=='__main__':
    main()
