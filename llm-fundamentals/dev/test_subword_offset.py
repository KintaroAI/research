"""F370. Verify paired learning and strict cost gates before using a real panel."""
import unittest

import numpy as np
import torch

import audit370
import offset_model as model
import offset_panel as panel
import offset_probe as probe
import rare_index
import subword_offset as study
from test_subword_prekeys import Prekeys,Long,StoryBank

eq = np.testing.assert_array_equal


class Offset(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.spec = dict(prior=np.linspace(.25,8,10000,dtype='f4'),
                         letters=np.arange(10000)%7!=0)

    def test_spending_gates(self):
        self.assertEqual(probe.gates(),16)
        self.assertTrue(probe.stop_early(4,3,9))
        self.assertFalse(probe.stop_early(5,3,9))
        self.assertFalse(probe.spend(387))
        self.assertTrue(probe.spend(388))
        self.assertFalse(probe.screen(dict(full=90,tree=45),dict(full=100,tree=51)))

    def test_warmup_and_schedule(self):
        a = model.schedule(32768)
        eq(a.shape,(4096,128))
        eq(a,model.schedule(32768))
        for row in a.reshape(16,-1):
            eq(np.sort(row),np.arange(32768))
        lr = model.rates()
        self.assertAlmostEqual(lr[0],.003/128)
        self.assertAlmostEqual(lr[127],.003)
        self.assertAlmostEqual(lr[-1],.0003)
        self.assertTrue((np.diff(lr[128:])<0).all())

    def test_disjoint_roles(self):
        docs = {'reserved'}
        a = np.arange(288,dtype='u2')
        rows = [({'doc':key},b) for key,b in zip(
            ['reserved','out','valid','repeat','last'],[a,a,a,a,a+7])]
        result,rejected = panel.select(rows,[1,0,1,1,1],2,docs,set(),set())
        self.assertEqual([r[0]['doc'] for r in result],['valid','last'])
        self.assertEqual(rejected,dict(document=1,outside_training=1,record_or_query=1))

    def test_negatives_exclude_true_address(self):
        x = np.random.default_rng(18).integers(32,size=(32,64))
        q = np.column_stack((x,x[:,:32]))
        sample = panel.negatives(x,q,[True]*32)
        ranking = rare_index.Rare(x,[True]*32).batch(q)[0]
        for i,row in enumerate(ranking):
            eq(sample['Hard'][i],row[row!=i][:2])
            self.assertEqual(len(set([i,*sample['Random'][i]])),3)

    def test_extra_negative_stays_private(self):
        torch.manual_seed(17)
        x = torch.randn(128,128)
        z = torch.randn(128,2,128)
        a = model.scores(x,x,z)
        z[3].zero_()
        b = model.scores(x,x,z)
        self.assertEqual(a.shape,(128,130))
        self.assertTrue((a[:,:128]==b[:,:128]).all())
        self.assertEqual((a!=b).sum(),2)

    def test_role_projections_and_independent_cpu_keys(self):
        rng = np.random.default_rng(8)
        m = model.fresh(self.spec)
        for length in (64,96):
            x = rng.integers(10000,size=(24,length))
            desired = model.encode(m,torch.from_numpy(x))
            w = {k:v.numpy() for k,v in m.state_dict().items()}
            audit370.compare_key(w,x,desired)
            assert np.linalg.norm(desired.astype('f8'),axis=1).min()>.999
        with torch.no_grad():
            m.record.project.weight.add_(torch.eye(128).roll(1,dims=0))
        eq(desired,model.encode(m,torch.from_numpy(x)))

    def test_both_roles_learn(self):
        rng = np.random.default_rng(30)
        data = {k:torch.from_numpy(rng.integers(10000,size=(256,n))) for k,n in [('x',64),('q',96)]}
        data.update(idx=torch.arange(128)[None])
        for k in model.ARMS:
            data[k] = torch.from_numpy(rng.integers(128,256,size=(256,2)))
        m = model.fresh(self.spec)
        for k in model.ARMS:
            m.zero_grad(set_to_none=True)
            loss,acc = model.batch_loss(m,data['x'],data['q'],data[k],data['idx'][0])
            loss.backward()
            self.assertTrue(loss>0 and acc>=0)
            for p in m.parameters():
                self.assertTrue(p.grad.isfinite().all() and p.grad.norm()>0)
        self.assertEqual(study.state(m),study.state(model.fresh(self.spec)))

    def test_tree_cost(self):
        self.assertEqual(probe.index.tree.tree.cost(12288,16),(286,48))
        label = probe.addresses(np.array([0,2,1]),np.array([1,0]))
        eq(label,[2,0])
        counts = probe.hits(np.array([[2,3,1,0],[2,3,4,0]]),label)
        self.assertEqual(counts,dict(first=1,found=2))

    def test_update_and_freeze(self):
        rng = np.random.default_rng(41)
        train = dict(x=torch.from_numpy(rng.integers(10000,size=(256,64))),
                     q=torch.from_numpy(rng.integers(10000,size=(256,96))),
                     Hard=torch.from_numpy(rng.integers(128,256,size=(256,2))),
                     idx=torch.arange(128).reshape(1,128))
        m = model.fresh(self.spec)
        initial = study.state(m)
        fixed = m.prior.clone()
        trace = torch.empty(1,3)
        opt = torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
        study.optimize(m,opt,model.rates(),train,'Hard',0,1,trace)
        self.assertTrue(torch.isfinite(trace).all() and trace[0,2]>0)
        self.assertNotEqual(initial,study.state(m))
        self.assertTrue(torch.equal(fixed,m.prior))
        expected = model.encode(m,train['q'])
        audit370.compare_key({k:v.numpy() for k,v in m.state_dict().items()},train['q'].numpy(),expected)


if __name__=='__main__':
    unittest.main()
