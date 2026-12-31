"""F469. Binary packing, branch isolation, counterfactuals and paired decisions."""
import unittest

import numpy as np
import torch

import audit469
import bitmerge_fit as fit
import bitmerge_io as io
import bitmerge_score as score
from envelope_fit import Reader


class TestMerge(unittest.TestCase):
    def test_hard(self):
        for n in (2,4):
            x = np.random.default_rng(1).choice([-1,1],size=(16,n,28))
            b = io.pack(x)
            self.assertEqual(len(b),16*n*28//8)
            np.testing.assert_array_equal(x,io.unpack(b,16,n))
            with self.assertRaises(AssertionError):
                io.unpack(b[:-1],16,n)
            x[1,0,0] = 0
            with self.assertRaises(AssertionError):
                io.pack(x)

    def test_initial(self):
        torch.manual_seed(1)
        leaf = Reader('JointBit',1.).requires_grad_(False)
        bank = torch.randn(8,4,6,256)
        wanted = leaf.emit(bank[:,3])
        for k in score.ARMS:
            m = fit.Encoder(k,leaf).to("cpu").eval()
            self.assertTrue(torch.equal(m.emit(bank[:,2:]),wanted))
            if k!='Direct':
                widths = []
                hook = m.message.writer.register_forward_pre_hook(lambda _,args:widths.append(len(args[0])))
                children = m.leaf_codes(bank)
                hook.remove()
                self.assertEqual(widths,[len(bank)]*4)
                pairs = torch.stack((m.merge(children[:,:2]),m.merge(children[:,2:])),1)
                self.assertTrue(torch.equal(m.merge(pairs),wanted))
                self.assertTrue(torch.equal(m.merge(io.swap(pairs,'Reverse')),children[:,1]))

    def test_donor(self):
        x = torch.randn(16,2,28)
        for action in ('Swap','Reverse'):
            changed = io.swap(x,action)
            self.assertTrue(torch.equal(io.swap(changed,action),x))
        z = io.swap(x,'Swap')
        self.assertTrue(torch.equal(z[:,1],x[:,1]))
        self.assertTrue(torch.equal(z[:8,0],x[8:,0]))

    def test_slices(self):
        rows = np.zeros((4,214),int)
        rows[0,[45,96,101,140,170]] = [1,2,3,4,4]
        rows[0,206:] = [1,2,3,3,4,5,6,0]
        rows[2,[96,80]] = [2,6]
        alpha = np.ones(7,bool)
        freq = np.ones(7,int)
        tags = audit469.masks(rows,[b'a']*7,freq)
        for d in ('2','4'):
            m = score.groups(rows,alpha,freq,d)
            for k,v in m.items():
                np.testing.assert_array_equal(v,tags[d][k])
        self.assertTrue(tags['2']['old'][0,2])
        self.assertTrue(tags['4']['old'][0,0])

    def test_outcomes(self):
        score.checks()
        def value(v):
            return np.full((64,8),float(v))
        x = {k:value(4) for k in ('Original','Raw14','Raw16','Raw62','RawSwap2','RawSwap4','Huffman')}
        x.update(Raw110=value(3),Raw206=value(2))
        for k in score.TREES:
            for end in ('1','2','4','2Swap','2Reverse','4Swap','4Reverse'):
                x[k+end] = value(4)
        x.update(Direct2=value(3.4),Direct2Swap=value(4),Tree2=value(3.5),Tree4=value(3.1))
        old = np.broadcast_to(np.arange(8)<4,(64,8))
        masks = {d:dict(old=old,new=~old) for d in ('2','4')}
        raw = score.qualify(x,masks)
        result = score.assess(x,masks)
        self.assertEqual(result['two']['Tree'],'success')
        self.assertEqual(result['four']['Tree'],'success')
        self.assertEqual(result['direct'],'negative')
        self.assertEqual(result['two']['Fixed'],'negative')
        audit469.verify(x,masks,result,raw)


if __name__=='__main__':
    unittest.main()
