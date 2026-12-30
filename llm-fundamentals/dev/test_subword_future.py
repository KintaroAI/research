"""F273 CPU fixtures. No training, checkpoint loads or report-model scores."""
import json
import os
from pathlib import Path
import unittest

import numpy as np
import torch

import audit273
import future_probe as p
import subword_future as runner


def packet(index):
    label = np.asarray(index)
    x = np.eye(256,dtype='<f2')[np.column_stack([label,label+5])]
    return x.view('u1').reshape(-1,1024)


def fixture():
    ix = np.tile(np.arange(4),16)
    truth = packet(ix)
    predictions = dict(Future=truth,Shift=packet(np.zeros_like(ix)),Raw=packet((ix+1)%4))
    mean = p.values(truth).mean(axis=0,dtype='f8')
    ids = np.arange(len(ix)*16).reshape(-1,16)
    ids[::2,10] = ids[::2,0]
    return predictions,truth,mean,ids


class FutureTests(unittest.TestCase):
    def test_disjoint(self):
        bad = np.zeros(4096,dtype=bool)
        bad[0] = True
        source = np.arange(4096,dtype='<u2')
        source[:10*32] = 0
        first,rows = p.locations(source,bad,36,71)
        self.assertTrue((first>=320).all())
        self.assertEqual(len(set(first//32)),36)
        second,later = p.locations(source,bad,32,71,[np.sort(p.signature(rows))])
        self.assertTrue(set(first).isdisjoint(second))
        self.assertTrue(set(map(bytes,later)).isdisjoint(map(bytes,rows)))
        np.testing.assert_array_equal(later,source[second[:,None]+np.arange(16)])
        with self.assertRaises(AssertionError):
            p.locations(np.ones_like(source),bad,2,71,[np.sort(p.signature(rows))])

    @unittest.skipUnless(os.getenv('F257_CORPUS'),'open F257 input path')
    def test_open_layout(self):
        positions,data,meta = p.schedule(Path(os.environ['F257_CORPUS']),dict(train=256,validation=128,report=256))
        for k in positions:
            self.assertEqual(len(data[k]),meta[k]['n'])
        a,b,c = [set(map(bytes,r)) for r in data.values()]
        self.assertTrue(a.isdisjoint(b|c) and b.isdisjoint(c))

    def test_rotation(self):
        rows = torch.arange(768)
        x = rows[:,None,None].expand(-1,2,256)
        y = runner.targets(x)
        expected = np.roll(np.arange(768).reshape(3,256),1,axis=1).ravel()
        np.testing.assert_array_equal(y[:,0,0].numpy(),expected)
        self.assertFalse((x==y).any())
        np.testing.assert_array_equal(np.sort(y[:,1,17].numpy()),rows.numpy())

    def test_temporal(self):
        self.assertEqual(p.qualify()['constant'],.25)
        keys,target,mean,ids = fixture()
        result = p.temporal(keys,target,mean,ids)
        self.assertEqual(result['disjoint'],32)
        self.assertEqual(result['arms']['Future']['accuracy'],1)
        self.assertEqual(result['arms']['Shift']['accuracy'],.25)
        self.assertEqual(result['arms']['Raw']['accuracy'],0)
        self.assertEqual(result['intervals']['vs_shift']['ci95'],[.75,.75])
        k = {n:audit273.unpack(x,len(ids)) for n,x in keys.items()}
        y = audit273.unpack(target,len(ids))
        self.assertTrue(all(audit273.temporal(k,y,mean,ids,result).values()))
        result['arms']['Future']['accuracy'] = .5
        with self.assertRaises(AssertionError):
            audit273.temporal(k,y,mean,ids,result)

    def test_ties_and_intervals(self):
        keys,target,mean,ids = fixture()
        rng = np.random.default_rng(p.SEED)
        for name in keys:
            keys[name] = packet(rng.integers(0,4,len(target)))
        target = packet(rng.integers(0,4,len(target)))
        rec = p.temporal(keys,target,mean,ids)
        inputs = {k:audit273.unpack(x,len(ids)) for k,x in keys.items()}
        y = audit273.unpack(target,len(ids))
        checks = audit273.temporal(inputs,y,mean,ids,rec)
        self.assertFalse(all(checks.values()))
        json.dumps(rec,allow_nan=False)

    def test_collapse(self):
        keys,target,_,_ = fixture()
        self.assertEqual(p.diagnostics(keys['Shift'])['rank'],0)
        self.assertEqual(p.diagnostics(target)['rank'],3.)
        self.assertEqual(p.diagnostics(target)['top'],.25)
        self.assertEqual(p.history(target,target)['mse'],0)
        broken = target.copy()
        broken[2] = 0
        with self.assertRaises(AssertionError):
            audit273.unpack(broken,len(broken))

    def test_decision(self):
        temporal = p.temporal(*fixture())
        score = dict(estimate=.4,ci95=[.26,.5],forward=.3,backward=.5,
                     joint=dict(gain=dict(ci95=[.01,.2])))
        arm = dict(natural=dict(full=dict(intact=score)))
        paired = {name:dict(natural=dict(full=dict(ci95=[.01,.04]))) for name in ('Raw','Shift')}
        self.assertEqual(p.decision(temporal,arm,paired)[1],'success')
        for name in paired:
            paired[name]['natural']['full']['ci95'][0] = 0.
            self.assertEqual(p.decision(temporal,arm,paired)[1],'negative')
            paired[name]['natural']['full']['ci95'][0] = .01
        temporal['intervals']['mse_vs_unit']['ci95'][0] = 0.
        self.assertEqual(p.decision(temporal,arm,paired)[1],'negative')
        temporal['intervals']['mse_vs_unit']['ci95'][0] = .01
        score['joint']['gain']['ci95'][0] = 0.
        self.assertEqual(p.decision(temporal,arm,paired)[1],'negative')


if __name__ == '__main__':
    unittest.main()
