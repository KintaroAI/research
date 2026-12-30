"""CPU boundaries, negative controls and scoring tests for F357."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import audit357
import bitdepth_wire as wire
import subword_bitdepth as study
from subword_precision import pack,unpack


class Checks(unittest.TestCase):
    def test_every_finite_half(self):
        alphabet = np.arange(65536,dtype='<u2').view('<f2')
        alphabet[~np.isfinite(alphabet)] = 0
        x = torch.tensor(alphabet.reshape(-1,2,256)).float()
        for bits in (3,4,16):
            raw = wire.pack(x,bits)
            np.testing.assert_array_equal(raw,audit357.reference(x.numpy(),bits))
            back = wire.unpack(raw,bits,'cpu')
            self.assertTrue(torch.equal(back,wire.channel(x,bits)))
            if bits<16:
                np.testing.assert_allclose(audit357.inverse(raw,bits),back.numpy(),rtol=.00051,atol=1e-7)
            if bits==4:
                np.testing.assert_array_equal(raw,pack(x,4))
                self.assertTrue(torch.equal(unpack(raw,4,'cpu'),back))
            if bits==3:
                self.assertTrue((wire.symbols(torch.zeros_like(x),bits)==4).all())

    def test_surrogate(self):
        x = torch.randn(4,2,256,requires_grad=True)
        g = torch.randn_like(x)
        for b in (3,4,16):
            self.assertTrue(torch.equal(torch.autograd.grad((wire.channel(x,b)*g).sum(),x)[0],g))

    def test_lossless(self):
        freq = [89,24,12,5,3,0,0]
        ids = np.random.default_rng(7).integers(len(freq),size=(11,256))
        ids[0] *= 0
        with TemporaryDirectory() as folder:
            stats = study.literals(ids,freq,Path(folder))
            audit357.lossless(Path(folder),freq,ids,stats)
            self.assertEqual(study.literals(ids,freq,Path(folder),True),stats)
        original,_ = wire.literal(ids,freq)
        for key in original:
            corrupt = {**original,key:original[key][:-1]}
            with self.assertRaises(AssertionError):
                wire.restore(corrupt,len(ids),len(freq))

    def test_schedule(self):
        x = np.arange(5000,dtype='<u2')
        rows,rates,meta = study.schedule(x,1001)
        direct,again = audit357.draws(x,1001)
        self.assertEqual(meta,direct)
        self.assertEqual(rows.shape,(1001*16,128))
        np.testing.assert_array_equal(rates,again)

    def test_score(self):
        hit = np.ones((512,256),bool)
        base = hit.copy()
        base[:,0] = False
        scores = dict(Three3=dict(acc=1,shuffle=0.1))
        fit = {k:dict(reason='complete',steps=30000) for k in ('Three','Control')}
        mask = dict(Three3=hit,Control3=base,Learned=hit,Hybrid=base)
        result = study.decide(scores,fit,mask)
        self.assertEqual(result['decision'],'success')
        audit357.decision(dict(arms=scores,training=fit,**result),mask)
        for bad in (dict(acc=.89,shuffle=0),dict(acc=1,shuffle=.71)):
            self.assertEqual(study.decide(dict(Three3=bad),fit,mask)['decision'],'negative')
        self.assertEqual(study.decide(scores,fit,dict(mask,Control3=hit))['decision'],'negative')
        self.assertEqual(study.decide(scores,{},mask)['decision'],'inconclusive')

    def test_stop(self):
        history = {'5000':dict(acc=.499,donor=.3),'10000':dict(acc=.45,donor=.2)}
        self.assertEqual(study.stop(history,10000,False),'weak')
        history['5000']['acc'] = .5
        self.assertEqual(study.stop(history,10000,False),'complete')
        self.assertEqual(study.stop(history,10000,True),'budget')


if __name__=='__main__':
    unittest.main()
