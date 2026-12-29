"""Synthetic CPU checks for the native 8K request study."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import audit219
import native_retry as n


def pair(i):
    names = ['Tom','Sam'] if i%2 else ['Lily','Lucy']
    gap = 300 if i<128 else 670
    return dict(first=22,gap=gap,target=22+gap+len(names[0]),original=i%2,pair=names)


def model():
    return n.branch_tree.install(n.old.op.Reader('Tree').eval(),'Key')


class Native(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(219)

    def test_checkpoint_integrity(self):
        with n.old.pilot.native.native(),tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual((n.names.probe.T,n.names.audit.WIDTH),(8192,8192))
            key = model()
            state = dict(info=dict(arm='Key',seed=1461),model=key.state_dict(),
                         optimizer=[{'step':100000} for _ in key.parameters()])
            path = root/'Key-1461-resume.pt'
            torch.save(state,path)
            identity = n.digest(path)
            setup = dict(source={},draws={'1461':'sample'})
            record = dict(**state['info'],source={},draw_sha='sample',seconds=10.,
                          elapsed=[.01]*1000,trace=[0]*1000,resume_sha=identity,
                          validation=[dict(step=i) for i in (0,*n.old.pilot.CHECKS,*n.old.CHECKS)])
            n.write(root/'Key-1461.json',record)
            control = dict(name='Key-1461',checkpoint=identity,seconds=10.,intact=dict(scores=[1.]))
            n.write(root/'Key-1461-scores.json',control)
            n.write(root/'Key-1461-verified.json',dict(**control,saved=n.digest(root/'Key-1461-scores.json')))
            with patch.object(n.old.op,'model',lambda a,s:model()):
                stamp,m,score = n.restore(root,1461,'Key',setup)
                self.assertEqual(stamp['weights'],identity)
                self.assertEqual(score,control['intact'])
                self.assertFalse(m.training or any(p.requires_grad for p in m.parameters()))
                n.write(root/'Key-1461.json',dict(record,resume_sha='bad'))
                with self.assertRaises(AssertionError):
                    n.restore(root,1461,'Key',setup)

    def test_empty_votes(self):
        z = torch.zeros(1,8192,1,3,64)
        z[...,2,:]=1
        base = n.branch_tree.attend(z,'Key')
        torch.testing.assert_close(base[0,0],torch.full((64,),1/141))
        read = n.retry.access(z,base,torch.tensor([0]),4)
        torch.testing.assert_close(read[0,:4],torch.ones(4,64))

    def test_suffix_union(self):
        z = torch.randn(3,900,2,3,64,dtype=torch.float64)
        context = torch.randn(3,900,128,dtype=torch.float64)
        pos = torch.tensor([260,639,872])
        y = n.wide(z,context,pos)
        torch.testing.assert_close(y,n.wide(z,context,pos,True),rtol=0,atol=1e-12)
        z[2,:233,0,2,:]+=1e4
        torch.testing.assert_close(y,n.wide(z,context,pos),rtol=0,atol=0)
        z[2,233,0,2,:]+=1e4
        altered = n.wide(z,context,pos)
        self.assertGreater(float((altered-y)[2,872].abs().max()),.01)
        torch.testing.assert_close(altered[2,873:],y[2,873:])

    @torch.inference_mode()
    def test_native_and_swapped(self):
        key = model()
        dense = n.old.op.Reader('Dense').eval()
        dense.load_state_dict(key.state_dict())
        x = torch.randint(256,(4,512))
        native = n.Reader(key,'Base')(x)
        torch.testing.assert_close(native,key(x),rtol=0,atol=0)
        torch.testing.assert_close(n.Reader(key,'KeyDense')(x),n.Reader(dense,'Dense')(x))
        self.assertTrue(all(len(layer.qkv._forward_hooks)==1 for layer in key.layers))
        self.assertGreater(float((native-dense(x)).abs().max()),.001)
        with self.assertRaises(ValueError):
            n.Reader(dense,'Ask4',[300])
        for policy,at in [('Stale4',62),('Ask4',8190),('Late4',8188)]:
            with self.assertRaises(ValueError):
                n.Reader(key,policy,[at])

    @torch.inference_mode()
    def test_exact_queries_and_causality(self):
        key = model()
        x = torch.randint(256,(4,512))
        before = key(x)
        edited = x.clone()
        edited[:,302:]=(edited[:,302:]+123)%256
        for arm,(offset,first) in n.OPEN.items():
            read = n.Reader(key,arm,[300])
            result = read(x)
            audit219.schedule(read.positions.numpy(),[{'target':301}],arm)
            begin = 300+offset
            torch.testing.assert_close(result[:,:begin],before[:,:begin])
            torch.testing.assert_close(result[:,:302],n.Reader(key,arm,[300])(edited)[:,:302])
            self.assertGreater(float((result-before).abs().max()),1e-6)
            probe = n.Reader(key,arm,[300],True)(x)
            torch.testing.assert_close(result[:,:305],probe[:,:305],atol=.0001,rtol=0)
            if first==3:
                torch.testing.assert_close(result[:,begin+4:],before[:,begin+4:])
        short = n.Reader(key,'Last4',[300])(x)
        torch.testing.assert_close(short,n.Reader(key,'WideLast4',[300])(x))

    @torch.inference_mode()
    def test_lexical_independence(self):
        key = model()
        rows = [pair(0),pair(129)]
        ids = torch.full((2,2,2,768),97,dtype=torch.uint8)
        for i,r in enumerate(rows):
            for j,a in enumerate(r['pair']):
                for k,b in enumerate(r['pair']):
                    for loc,name in [(r['first'],a),(r['target'],b)]:
                        ids[i,j,k,loc:loc+len(name)] = torch.tensor(list(name.encode()))
        def reader():
            return n.Reader(key,'Ask4',n.signals(rows))
        lp,pos = n.scoring.score_names(reader(),rows,ids)
        values,trace = audit219.replay(reader(),rows,ids)
        np.testing.assert_array_equal(pos,trace)
        np.testing.assert_allclose(lp,values,rtol=0,atol=1e-10)
        audit219.schedule(pos,rows,'Ask4')
        with self.assertRaises(AssertionError):
            audit219.schedule(pos,rows,'Late4')
        self.assertTrue((lp[1,:,:,3]==0).all())

    def test_accounting_and_evidence(self):
        rows = [pair(i) for i in range(256)]
        self.assertEqual(n.work(rows),audit219.accounting(rows))
        lp = -np.random.default_rng(219).random((128,2,2,4))
        lp[0::2,:,1,0]=lp[0::2,:,0,0]
        lp[1::2,:,:,3]=0
        groups = n.describe(lp,rows[:128])
        self.assertEqual(groups['same']['initial'],0)
        got = audit219.paired(lp,rows[:128],groups)
        np.testing.assert_array_equal(got,n.retry.src.pairs(lp.sum(-1)))
        groups['different']['suffix_bits']+=.1
        with self.assertRaises(AssertionError):
            audit219.paired(lp,rows[:128],groups)

    def test_decision_controls(self):
        for wins,verdict in ((80,'success'),(79,'negative'),(100,'negative')):
            records = {}
            for a in n.ARMS:
                count = dict(Dense=100,Ask4=wins,Stale4=100 if wins==100 else 12).get(a,16)
                z = np.zeros((256,2,2))
                z[:count]=np.eye(2)
                records[a]=z
            result = n.decision({'1461':records,'1462':records})
            self.assertEqual(result['decision'],verdict)
            hits = {k:n.retry.src.pairs(v[:128]) for k,v in records.items()}
            self.assertEqual(audit219.decision(hits,result['starts']['1461']),verdict=='success')


if __name__=='__main__':
    unittest.main()
