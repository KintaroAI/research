import unittest
import numpy as np
import torch
import retrain_experts as re


class TestReplication(unittest.TestCase):
    def test_match(self):
        for kind in ('SG','GS','joint'):
            runs=re.schedule(kind,256)
            for letter in 'SG':
                self.assertEqual([i for k,i in runs if k==letter],list(range(256)))
            self.assertEqual(''.join(k for k,i in runs),
                             'SG'*256 if kind=='joint' else kind[0]*256+kind[1]*256)

    def test_shuffle(self):
        original={k:np.arange(1024) for k in 'SG'}
        shuffled=re.fresh(original)
        for k in 'SG':
            np.testing.assert_array_equal(np.sort(shuffled[k]),original[k])
        self.assertFalse(np.array_equal(shuffled['S'],shuffled['G']))
        self.assertFalse(np.array_equal(re.tape(),re.ex.even_tape()))
        np.testing.assert_array_equal(np.bincount(re.tape()),[1024,1024])

    def test_cost(self):
        torch.manual_seed(7)
        random=torch.rand(10,128,1)
        single=re.scores(list(random),[0]*10,False)
        doubled=re.scores(list(random.expand(-1,-1,2)),[0]*10,True)
        np.testing.assert_allclose(single['routed'],doubled['routed'],rtol=0,atol=1e-12)
        self.assertTrue((doubled['best']==0).all())

    def test_early(self):
        arms={k:dict(scores=dict(updates=512)) for k in re.BRANCHES}
        answer=re.decisions(arms)
        self.assertFalse(answer['primary']['passed'])
        self.assertTrue(all(r['stopped'] for r in answer['singles'].values()))


if __name__=='__main__':
    unittest.main()
