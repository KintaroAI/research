"""Synthetic CPU tests for F224. No archived task data or checkpoints."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import audit224 as audit
import last_retry as retry


def key():
    return retry.pin.branch_tree.install(retry.pin.old.op.Reader('Tree').eval(),'Key')


def examples():
    cases = []
    for i in range(256):
        pair = ['Lily','Lucy'] if i%2 else ['Sam','Tom']
        gap = 300 if i<128 else 640
        cases.append(dict(pair=pair,first=6200,original=1,target=6200+len(pair[0])+gap,
                          gap=gap,prefix_counts=[0,int(i%7==0)]))
    return cases


class LastLayer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(224)

    def test_sliding(self):
        z = torch.randn(2,768,2,3,7,dtype=torch.float64)
        q,k,v = z.transpose(1,2).unbind(3)
        i = torch.arange(768)
        lag = i[:,None]-i[None,:]
        valid = (lag>=0)&(lag<640)
        scores = q@k.transpose(2,3)/7**.5
        reference = scores.masked_fill(~valid,-torch.inf).softmax(-1)@v
        call = retry.F.scaled_dot_product_attention
        with patch.object(retry.F,'scaled_dot_product_attention',wraps=call) as sdpa:
            y = retry.sliding(z)
            args,kw = sdpa.call_args
            self.assertEqual(args[0].shape,(4,24,32,7))
            self.assertEqual(args[1].shape,(4,24,672,7))
            self.assertEqual(kw['attn_mask'].shape,(1,24,32,672))
        torch.testing.assert_close(y,reference.transpose(1,2).flatten(2),rtol=0,atol=1e-12)
        with self.assertRaises(ValueError):
            retry.sliding(z[:,:767])

    def test_window_boundary(self):
        z = torch.zeros(1,704,1,3,8)
        z[0,0,:,2] = 1
        z[0,641,:,2] = 17
        y = retry.sliding(z)
        torch.testing.assert_close(y[0,639],torch.full((8,),1/640))
        torch.testing.assert_close(y[0,640],torch.zeros(8))
        torch.testing.assert_close(y[0,641],torch.full((8,),17/640))

    @torch.inference_mode()
    def test_readout_identity(self):
        model = key()
        x = torch.randint(256,(4,1024))
        base = model(x)
        self.assertTrue(all(len(layer.qkv._forward_hooks)==1 for layer in model.layers))
        torch.testing.assert_close(base,retry.forward(model,x,'Base'))
        for panel,arm in [('Global','Last4'),('Wide','WideLast4')]:
            z = retry.forward(model,x,panel)
            for first in (0,638,861):
                direct = retry.pin.Reader(model,arm,[first],True)(x)
                expected = base.clone()
                expected[:,first:first+4] = z[:,first:first+4]
                torch.testing.assert_close(expected,direct,rtol=0,atol=1e-4)
            edited = x.clone()
            edited[:,849:] ^= 31
            changed = retry.forward(model,edited,panel)
            torch.testing.assert_close(z[:,:849],changed[:,:849],rtol=0,atol=1e-6)
            self.assertGreater(float((z-changed).abs().max()),.001)
        unsafe = retry.pin.Reader(model,'Ask4',[310])(x)
        self.assertGreater(float((unsafe[:,314:330]-base[:,314:330]).abs().max()),1e-5)
        with self.assertRaises(ValueError):
            retry.forward(model,x,'Ask4')

    @torch.inference_mode()
    def test_automatic_reads(self):
        model = key()
        x = torch.full((2,1024),97)
        x[0,[200,256,257,260,440,901,1023]] = 67
        base = model(x)
        full = retry.forward(model,x,'Global')
        for tag,delay in [('Auto',0),('Delay64',64)]:
            pos = audit.text.online(x.numpy(),delay)
            expected = base.clone()
            for i,seq in enumerate(pos):
                ids = seq[seq>=0]
                expected[i,ids] = full[i,ids]
            torch.testing.assert_close(expected,retry.forward(model,x,tag),rtol=0,atol=1e-4)
            self.assertEqual(pos[0,0],256+delay)
            self.assertEqual(pos[0,3],260+delay)

    def test_text_counts_and_work(self):
        rng = np.random.default_rng(224)
        w = torch.randint(65,125,(32,8193))
        paths = retry.schedules(w)
        data = {a:rng.random((32,8192,2)).astype('f') for a in retry.READERS}
        for arm,x in data.items():
            x[:,:,1] = x[:,:,1]>.5
        tokens = w[:,:-1].numpy()
        stats,changes = retry.text_stats(data,paths,tokens)
        audit.inspect_text(data,paths,tokens,stats,changes)
        stats['Auto']['automatic']['bpb']+=.01
        with self.assertRaises(AssertionError):
            audit.inspect_text(data,paths,tokens,stats,changes)
        self.assertEqual(retry.work(examples(),paths),audit.budget(examples(),paths))

    @torch.inference_mode()
    def test_score_replay(self):
        model = key()
        x = torch.randint(256,(3,768+1))
        with tempfile.TemporaryDirectory() as tmp,patch.object(retry,'N',3),patch.object(retry,'T',768):
            path = Path(tmp)/'text.npy'
            with patch.object(retry.auto,'timed',lambda f:(f(),dict(seconds=1))):
                values,item = retry.text_trial(model,'Wide',x,path,None)
            other,record = retry.text_trial(model,'Wide',x,path,item)
            np.testing.assert_array_equal(other,values)
            self.assertEqual(item,record)
            x[0,-1] ^= 3
            with self.assertRaises(AssertionError):
                retry.text_trial(model,'Wide',x,path,item)

    def test_four_required_contrasts(self):
        draws = np.random.default_rng(224).integers(128,size=(5000,128))
        for count,base,outcome in ((80,10,'success'),(79,10,'negative'),(80,80,'negative')):
            results = {}
            for s in audit.SEEDS:
                scores = results[s] = {}
                for tag in (*audit.FEATURES,*audit.BASES):
                    raw = np.full((256,2,2),-5.)
                    for i in [0,128]:
                        n = 100 if tag=='Dense' else 92 if tag=='Last4' else 11
                        if i and s=='1462':
                            n = dict(Last4=count,Base=base).get(tag,n)
                        raw[i:i+n]+=np.eye(2)
                    scores[tag] = dict(scores=raw.tolist())
            judge = retry.decision(results,draws)
            self.assertEqual(judge['decision'],outcome)
            audit.verdict(results,judge)
            judge['starts']['1462']['medium']['cost']['Base']['delta_bits']+=.001
            with self.assertRaises(AssertionError):
                audit.verdict(results,judge)


if __name__=='__main__':
    unittest.main()
