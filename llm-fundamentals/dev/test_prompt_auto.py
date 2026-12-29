"""Synthetic CPU checks. No archived stories or checkpoints required."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import audit216
import prompt_auto as auto


class Automatic(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(216)

    def test_prefix_quota_and_displacement(self):
        for t in (1,127,256,257,511,512,513,2048,8192):
            x = torch.randint(0,256,(5,t),dtype=torch.uint8)
            x[0].fill_(65)
            x[1].fill_(97)
            x[2].fill_(90)
            x[3].fill_(91)
            x[4,-2:]=66
            for a,k in auto.DELAYS.items():
                p = auto.schedule(x,a).numpy()
                np.testing.assert_array_equal(p,audit216.online(x.numpy(),k))
                self.assertFalse((p[[1,3]]>=0).any())
                for row in p:
                    ids = row[row>=0]
                    self.assertTrue((np.diff(ids)>0).all())
                    self.assertLessEqual(len(ids),6*math.ceil(math.log2(t)))
        row = auto.schedule(x,'Auto')[0,::3]
        self.assertEqual(row[:18].tolist(),list(range(256,310,3)))
        self.assertEqual(row[18:].tolist(),[512,515,1024,1027,2048,2051,4096,4099])

    def test_prefix_equivalence(self):
        x = torch.full((2,1030),97)
        x[:,[255,256,257,258,259,264,512,1023,1029]]=65
        x[1,301:600]=90
        for a in auto.DELAYS:
            out = auto.schedule(x,a)
            for n in (256,257,258,266,300,320,321,512,513,1025):
                short = auto.schedule(x[:,:n],a)
                edit = x.clone()
                edit[:,n:]=90
                changed = auto.schedule(edit,a)
                for i in range(len(x)):
                    prefix = out[i][(out[i]>=0)&(out[i]<n)]
                    torch.testing.assert_close(prefix,short[i][short[i]>=0])
                    torch.testing.assert_close(prefix,changed[i][(changed[i]>=0)&(changed[i]<n)])

    def test_reads_and_padding(self):
        x = torch.full((3,512),97)
        x[0,[256,400,511]]=65
        x[1,495]=90
        z = torch.randn(3,512,2,3,64)
        cheap = torch.randn(3,512,128)
        dense = auto.old.src.crossed.attend(z,'dense')
        for arm in ('Base',*auto.DELAYS):
            pos = auto.schedule(x,arm)
            y = auto.access(z,cheap,pos)
            direct = auto.access(z,cheap,pos,True)
            torch.testing.assert_close(y,direct)
            expected = cheap.clone()
            for i,p in enumerate(pos):
                valid = p[p>=0]
                expected[i,valid] = dense[i,valid]
            torch.testing.assert_close(y,expected)

    @torch.inference_mode()
    def test_end_to_end_causality(self):
        m = auto.old.src.crossed.Reader('Dense').eval()
        x = torch.full((2,512),97)
        x[:,[256,319,425,509]]=65
        late = x.clone()
        late[:,320:]=90
        for base,a in auto.ARMS:
            reader = auto.Reader(m,base,a)
            full = reader(x)
            torch.testing.assert_close(reader(late)[:,:320],full[:,:320],rtol=0,atol=1e-6)
            if base!='Dense':
                baseline = auto.Reader(m,base,'Base')(x)
                torch.testing.assert_close(full[:,:256],baseline[:,:256])
                if a!='Base':
                    self.assertGreater(float((full-baseline).abs().max()),1e-6)

    def test_accounting(self):
        for t in (2048,8192):
            self.assertEqual(auto.routine(t),audit216.budget(t))
        x = torch.full((4,512),97)
        x[0,[256,303,501]]=65
        x[1,[302,319,448]]=66
        x[2,510]=90
        rows = [dict(target=303,pair=['Tom','Sam'])]*4
        control = auto.schedule(x,'Auto').numpy()
        for a in auto.DELAYS:
            p = auto.schedule(x,a).numpy()
            for r in (rows,None):
                self.assertEqual(auto.counts(p,control,512,r),audit216.accounting(p,control,512,r))
        bad = control.copy()
        bad[0,1] = bad[0,0]
        with self.assertRaises(AssertionError):
            audit216.accounting(bad,control,512,rows)

    def test_complete_schedule_audit(self):
        # The schedule is identical for all four counterfactual spellings.
        ids = torch.full((256,2,2,2048),97,dtype=torch.uint8)
        ids[:,:,:,262:1400:73] = 65
        ids[:,:,:,1303] = torch.tensor([84,83],dtype=torch.uint8)
        rows = [dict(target=1303,pair=['Tom','Sam'])]*256
        windows = torch.full((32,8193),97,dtype=torch.uint8)
        windows[0,256:] = 65
        windows[1,8191] = 90
        paths = auto.schedules((rows,ids),windows)
        work = auto.work(rows,paths)
        with tempfile.TemporaryDirectory() as root:
            file = Path(root)/'routes.npz'
            np.savez(file,**paths)
            x = windows[:,:-1].numpy()
            result = audit216.check_routes(file,work,rows,ids.flatten(0,2).numpy(),x)
            expected = auto.text_groups(x,paths['text_Auto'])
            for key,value in result.items():
                np.testing.assert_array_equal(value,expected[key])
        self.assertEqual(work['text']['exhausted_rows'],1)
        self.assertGreater(work['names']['Delay64']['far']['padding'],0)
        self.assertEqual(work['text']['Auto']['allocated'],work['text']['Delay64']['allocated'])

    def test_teacher_forcing(self):
        class Sequence:
            def __call__(self,tokens):
                self.positions = auto.schedule(tokens,'Auto')
                return torch.nn.functional.one_hot((tokens+1)%256,256).float()*9
        x = torch.arange(512).remainder(256).expand(2,2,2,-1)
        m = Sequence()
        rows = [dict(target=302,pair=['Tom','Sam']),dict(target=508,pair=['Lily','Lucy'])]
        letters,p = auto.score_names(m,rows,x)
        alternate,q = auto.score_names(m,rows,x,True)
        np.testing.assert_allclose(letters,alternate,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(p,q)
        self.assertTrue((letters[0,:,:,3]==0).all())
        self.assertTrue((letters[:,:,:,:3]>-.04).all())
        windows = torch.arange(513).remainder(256).expand(2,-1)
        y,trace = auto.score_text(m,windows)
        np.testing.assert_allclose(y,auto.score_text(m,windows,True)[0],atol=1e-5,rtol=0)
        masks = auto.text_groups(windows[:,:-1].numpy(),trace)
        audit216.check_ordinary(y,masks,auto.ordinary(y,masks))

    def test_families_and_decision(self):
        rows = [dict(original=0,pair=['Tom','Sam'])]*43+[dict(original=0,pair=['Lily','Lucy'])]*85
        lp = -np.random.default_rng(216).random((128,2,2,4))
        lp[:43,:,:,3] = 0.
        lp[43:,:,1,0] = lp[43:,:,0,0]
        saved = auto.names_by_gap(lp,rows)
        self.assertEqual(saved['same']['initial'],0)
        audit216.check_names(lp,rows,saved)
        weak = np.zeros((128,2,2))
        good = np.broadcast_to(np.eye(2),weak.shape).copy()
        raw = {a:good if a.endswith('Auto') else weak for a in audit216.TAGS}
        prior = {a+'Late':{'scores':good.tolist()} for a in auto.old.BASES}
        hits = {a:auto.old.src.pairs(x) for a,x in raw.items()}
        for delta,decision in ((0.,'success'),(.006,'negative')):
            text = {a:.8+(delta if a=='LocalAuto' else 0) for a in audit216.TAGS}
            rec = {a:{'text':{'all':{'bpb':v}}} for a,v in text.items()}
            def two(v):
                return {'1461':v,'1462':v}
            summary = auto.decide(two(rec),two(raw),rows,two(prior))
            self.assertEqual(summary['decision'],decision)
            ok = audit216.check_decision(hits,text,rows,prior,summary['starts']['1461'])
            self.assertEqual(ok,decision=='success')


if __name__=='__main__':
    unittest.main()
