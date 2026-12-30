"""F296 checks for marker scoring, deterministic replacements, clipping and verdicts."""
import json
import os
from pathlib import Path
import unittest

import numpy as np
import torch

import audit296 as audit
import prevention_panel as panel
import subword_prevention as runner


class Prevention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path.home()/'data/research/llm-fundamentals'
        cls.f257 = Path(os.environ.get('F257_CORPUS',data/'exp_00257/001_corpus'))
        cls.f292 = Path(os.environ.get('F292_PANEL',data/'exp_00292/001_integrity'))
        cls.p = runner.markers.sources(cls.f257)
        cls.stream = np.memmap(cls.f257/'report.bin',mode='r',dtype='<u2')
        cls.banks = {}
        for name,old in [('F259','F259'),('Reference','F263')]:
            with np.load(cls.f292/(old+'Mean.npz')) as f:
                bank = cls.banks[name] = dict(f)
                bank['legacy'] = cls.banks['F259']['natural'][0]

    def test_eligibility_and_legacy(self):
        stats = panel.cross(self.p,self.banks,self.f292)
        self.assertEqual(stats['losses'],810)
        audit.cross_card(dict(card=stats),self.p,self.banks,self.f292)
        for bank in self.banks.values():
            self.assertEqual(panel.legacy(self.p,bank),audit.legacy(self.p,bank))
        bad = dict(self.banks['Reference'])
        bad['pred'] = (bad['pred']+1)%10000
        with self.assertRaises(AssertionError):
            panel.cross(self.p,dict(self.banks,Reference=bad),self.f292)

    def test_alteration(self):
        rng = np.random.default_rng(296)
        draws = panel.injections()
        np.testing.assert_array_equal(draws['ids'],panel.injections()['ids'])
        self.assertEqual(draws['ids'].shape,(30000,32))
        self.assertTrue(np.bincount(draws['ids'].ravel(),minlength=10000).min()>0)
        rows = torch.arange(3200,dtype=torch.int32).unfold(0,64,1)
        ix = torch.as_tensor(rng.integers(len(rows),size=32))
        ix[1] = ix[0]
        pos = torch.arange(32)*2
        pos[-1] = 63
        ids = torch.arange(32)+999
        ids[1] = rows[ix[1],pos[1]]
        before = rows.clone()
        for arm in panel.FITS:
            x = runner.batch(rows,ix,arm,pos,ids)
            self.assertTrue(torch.equal(rows,before))
            diff = (x!=rows[ix]).sum(1)
            if arm=='Freeze':
                self.assertEqual(int(diff.sum()),0)
            else:
                self.assertEqual(int(diff.sum()),31)
                self.assertEqual(int(diff.max()),1)
                self.assertTrue(torch.equal(x[torch.arange(32),pos],ids))

    def test_mask(self):
        x = torch.ones(10003,2,requires_grad=True)
        x.register_hook(runner.freeze_gradient)
        x.sum().backward()
        self.assertEqual(int(x.grad[:10000].count_nonzero()),0)
        self.assertEqual(x.grad[10000:].tolist(),[[1.,1.]]*3)
        self.assertEqual(int(x.count_nonzero()),20006)

    def test_counts(self):
        train = runner.stream(self.f257,'train')
        starts,rates = runner.rec.schedule(len(train))
        self.assertEqual(len(starts),len(rates))
        draws = panel.injections()
        for arm in panel.FITS:
            uniform = arm=='Uniform'
            n = 600
            expected = audit.exposure(train,starts[:n],draws['pos'][:n],draws['ids'][:n],uniform)
            got = panel.exposure(train,starts,draws,n,uniform)
            for k,x in expected.items():
                np.testing.assert_array_equal(got[k],x)
            summary = panel.summary_exposure(got,self.p,uniform)
            self.assertEqual(summary['by_type']['all']['total'],64*32*n)
            self.assertEqual(summary['replacements'],32*n if uniform else 0)
            self.assertEqual(summary,json.loads(json.dumps(summary,allow_nan=False)))

    def test_verdict(self):
        runner.controls()
        report = {str(8<<d):dict(all=dict(base=128818,correct=127508,donor=1751,n=131072),
                                 spans=dict(base=1023,correct=819,n=2048)) for d in range(4)}
        for loss in (160,162,163):
            for now in (4977,4978):
                for steps in (10000,30000):
                    args = (steps,810,loss,now,report)
                    self.assertEqual(panel.verdict(*args),audit.decision(*args))
        self.assertEqual(panel.verdict(30000,810,162,4978,report)['decision'],'success')
        report['64']['all']['correct'] -= 1
        self.assertEqual(panel.verdict(30000,810,162,4978,report)['decision'],'negative')
        movement = panel.changes(dict(primary=dict(lost_ids=[1,2])),dict(primary=dict(lost_ids=[2,3])))
        self.assertEqual(movement,dict(new=1,persistent=1,prevented=1,reduction=0.))

    def test_report(self):
        targets = self.stream[np.arange(2048)[:,None]*768+np.arange(64)]
        report = {}
        banks = dict(self.banks)
        for j,arm in enumerate(('Reference',*panel.FITS)):
            pred = np.tile(targets,(4,2,1,1))
            pred[:,0,:,j::13] = (pred[:,0,:,j::13]+1)%10000
            pred[:,1] = pred[:,0,::-1]
            report[arm] = dict(ids=targets,pred=pred)
            summary = panel.report_groups(self.p,report['Reference'],report[arm])
            self.assertEqual(summary,audit.counts(targets,report['Reference']['pred'],pred,audit.audit292.bands(self.p)))
            banks[arm] = dict(self.banks['Reference'])
            if j:
                banks[arm]['natural'] = (banks[arm]['natural']+1)%10000
        examples = panel.examples(self.f257,self.p,banks,report)
        audit.review_examples(dict(examples=examples),self.p,self.stream,self.f257,banks,
                              {k:v['pred'] for k,v in report.items()})


if __name__=='__main__':
    assert __debug__
    unittest.main()
