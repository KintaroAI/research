"""F292 CPU controls. No checkpoint, optimizer or CUDA initialization required."""
import json
import os
from pathlib import Path
import unittest
import numpy as np
import torch

import audit292 as audit
import integrity_panel as bench
import subword_integrity as runner


def mock(panel,damaged=False):
    target = np.arange(10000,dtype='<u2')
    pred = np.broadcast_to(target[:,None,None],(10000,4,8)).copy()
    real = np.tile(panel['rows'].ravel()[panel['offset']],(4,1))
    if damaged:
        selected = np.intersect1d(np.flatnonzero(panel['first']>=0),audit.bands(panel)['primary'])[:32]
        pred[selected] = (pred[selected]+1)%10000
        pred[8281,:,0] = 15
        ix = np.isin(real[0],selected[:16])
        real[0,ix] = (real[0,ix]+1)%10000
        real[3,::3] = (real[3,::3]+3)%10000
    rank = (1+(pred!=target[:,None,None]).astype('<u2'))
    return dict(pred=pred,rank=rank,ties=np.ones_like(rank),natural=real)


class Markers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f257 = Path(os.environ.get('F257_CORPUS',Path.home()/'data/research/llm-fundamentals/exp_00257/001_corpus'))
        cls.panel = bench.sources(cls.f257)

    def test_indices(self):
        runner.controls(self.panel)
        x = bench.markers(self.panel['seeds'])
        for i in (0,6,7,14,31,32,8281*32,319999):
            token,rem = divmod(i,32)
            carrier,position = divmod(rem,8)
            marker = self.panel['seeds'][carrier].copy()
            marker[position] = token
            np.testing.assert_array_equal(marker,x[i])
        real = self.panel['rows'].ravel()[self.panel['offset']]
        self.assertEqual(len(real),7830)
        self.assertEqual(len(np.unique(real[:7808])),7808)
        np.testing.assert_array_equal(self.panel['first'][real[:7808]],self.panel['requests'][:7808])

    def test_order(self):
        scores = torch.tensor([[0.,2.,2.,1.],[0.,2.,2.,1.],[2.,3.,4.,5.]],dtype=torch.bfloat16)
        ranks,bounds = runner.ranks(scores,torch.tensor([2,3,0]))
        self.assertEqual(ranks.tolist(),[[1,1,2],[1,3,1],[3,4,1]])
        self.assertEqual(bounds.tolist(),[[2,0,2],[2,0,1],[5,2,2]])

    def test_control_and_audit(self):
        p = self.panel
        before,after = mock(p),mock(p,True)
        b,old = audit.recount(p,before)
        a,new = audit.recount(p,after)
        self.assertEqual(b,bench.overview(p,before))
        self.assertEqual(a,bench.overview(p,after))
        self.assertEqual(a['8281']['synthetic'],[0,4,4,4,4,4,4,4])
        rng = np.random.default_rng(292)
        l,r = rng.normal(size=(2,10000,4)).astype('f4')
        pair = bench.paired(p,before,after,l,r)
        audit.check_pair(pair,p,old,new,after,l,r)
        self.assertEqual(pair['decision'],'success')
        self.assertEqual(pair['primary']['lost'],32)
        self.assertEqual(pair['primary']['confirmed'],16)
        reverse = bench.paired(p,after,before,r,l)
        audit.check_pair(reverse,p,new,old,before,r,l)
        self.assertEqual(reverse['decision'],'negative')
        self.assertEqual(reverse['primary']['gained'],32)
        banks = dict(A=before,B=after)
        examples = bench.examples(self.f257,p,banks,dict.fromkeys(bench.CHAINS,pair))
        stream = np.memmap(self.f257/'report.bin',mode='r',dtype='<u2')
        audit.check_examples(self.f257,stream,p,examples,banks)
        self.assertEqual(json.loads(json.dumps([examples,pair,a,b],allow_nan=False)),[examples,pair,a,b])
        pair['primary']['confirmed'] -= 1
        with self.assertRaises(AssertionError):
            audit.check_pair(pair,p,old,new,after,l,r)

    def test_zero_hits(self):
        p = self.panel
        constant = mock(p)
        constant['pred'].fill(12)
        constant['rank'].fill(1)
        constant['ties'].fill(10000)
        scores = bench.overview(p,constant)['all']
        self.assertEqual(scores['missed'],9999)
        self.assertEqual(scores['perfect'],1)
        self.assertEqual(scores['tied_top'],320000)
        self.assertEqual(scores['accuracy'],.0001)
        self.assertEqual(scores['top5'],1.)


if __name__=='__main__':
    assert __debug__
    unittest.main()
