"""CPU checks for F405 rank, addressing, duplicates and gates."""
import unittest

import numpy as np
import torch

import audit405
import bankread_lookup as bank


class Tests(unittest.TestCase):
    def test_rank(self):
        rng = np.random.default_rng(27)
        key = rng.normal(size=(256,128)).astype('f4')
        key[5] = key[0]
        q = np.repeat(key,4,axis=0)
        q[99:] = rng.normal(size=q[99:].shape)
        q[180] = 0
        widths = (2,16,32,128,256)
        ranks = bank.rank(torch.from_numpy(q),torch.from_numpy(key),widths)
        np.testing.assert_array_equal(audit405.rank(q,key,widths),ranks)
        for i in (0,4,14,20,23,180,897,1023):
            for j,w in enumerate(widths):
                base = i//(w*4)*w
                indices = sorted(range(base,base+w),key=lambda k:-sum(float(a)*float(b) for a,b in zip(q[i],key[k])))
                target = i//4
                self.assertEqual(ranks[i,j].tolist(),[indices[0],1+indices.index(target),1+indices.index(target^(w//2))])
        self.assertEqual(ranks[180,-1].tolist(),[0,46,174])
        self.assertEqual(ranks[20,-1,0],0)
        self.assertEqual(ranks[20,-1,1],2)

    def test_bad_numbers(self):
        key = torch.ones(4,128)
        for bad in (float('inf'),float('nan')):
            q = torch.ones(16,128)
            q[1,1] = bad
            with self.assertRaises(AssertionError):
                bank.rank(q,key,(2,4))

    def test_repeat(self):
        q = np.arange(128).reshape(16,8)
        a = q.copy()
        q[8] = q[0]
        q[10,:6] = q[1,:6]
        a[8] = a[0]
        for width in (6,8):
            pos,n = bank.classes(q[:,:width])
            p,count,_ = audit405.exact_keys(q[:,:width])
            np.testing.assert_array_equal(p,pos)
            np.testing.assert_array_equal(n,count)
        metrics,_ = bank.measure(pos,a[pos],q,a,n==1)
        self.assertEqual(metrics['found'],15)
        self.assertEqual(metrics['quote'],16)
        self.assertEqual(metrics['exact'],16)
        self.assertEqual(metrics['joint'],15)
        self.assertEqual(metrics['joint_unique'],14)
        self.assertEqual(metrics['same_story'],15)

    def test_gate(self):
        n = 320
        hit = {k:np.zeros(n,bool) for k in ('Hybrid16','HybridBad16','Three16','Shuffled16','HybridChosen',
                                          'ThreeChosen','HybridDamaged')}
        hit['Hybrid16'][::4] = True
        hit['HybridChosen'][::16] = True
        self.assertEqual(bank.compare(hit,200)['decision'],'success')
        self.assertEqual(bank.compare(hit,201)['decision'],'negative')
        hit['Hybrid16'][0] = False
        self.assertEqual(bank.compare(hit,100)['decision'],'negative')
        hit['Hybrid16'][0] = True
        hit['HybridDamaged'] = hit['HybridChosen']
        self.assertEqual(bank.compare(hit,100)['decision'],'negative')


if __name__=='__main__':
    unittest.main()
