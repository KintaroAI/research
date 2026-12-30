"""F269 CPU fixtures only. No model loads or evaluation on real holdout messages."""
import os
from pathlib import Path
import unittest

import numpy as np

import audit269
import natural_gallery as g
from subword_gallery import cosine, markers
from subword_natural import primary


def synthetic():
    z = np.zeros((2560,6))
    labels = np.full(2560,-1,dtype='i8')
    for k in range(4):
        z[g.FIXED[:,:,:,k],k] = 1
        labels[g.FIXED[:,:,:,k]] = k
    z[g.NEUTRAL,5] = 1
    ix = np.arange(64)
    pool = np.broadcast_to((ix[:,None,None,None]%2 == ix%2),(64,2,4,64)).copy()
    return z,labels,pool


class NaturalTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('F257_CORPUS') and os.getenv('F268_PANEL'), 'open panel paths')
    def test_open_layout(self):
        data = g.build(Path(os.environ['F257_CORPUS']),Path(os.environ['F268_PANEL']))
        self.assertEqual(data.panel.audit['pool_min'],dict(full=15,strict=11))
        self.assertEqual(data.pilot.shape,(16,8))
        self.assertEqual(data.panel.audit['strict_lines'],audit269.LINES)
        rows = data.panel.ids
        base = rows[g.INTACT]
        fixed = rows[g.FIXED]
        self.assertTrue(np.all((fixed != base[:,:,:,None,:]).sum(axis=-1) <= 1))
        self.assertTrue(np.all((rows[g.NEUTRAL] != base).sum(axis=-1) == 1))

    def test_ties(self):
        self.assertEqual(g.qualify()['tied'],.25)
        z,labels,pool = synthetic()
        out = g.evaluate(cosine(z),pool,labels)
        for size in g.PANELS:
            report = out[size]
            self.assertEqual(report['intact']['estimate'],1)
            self.assertEqual(report['fixed']['estimate'],1)
            self.assertEqual(report['fixed']['joint']['gain']['estimate'],.75)
            self.assertEqual(report['neutral']['estimate'],.25)
            self.assertNotIn('joint',report['neutral'])
            self.assertAlmostEqual(report['mixed']['p5']['estimate'],1.)
        self.assertTrue(all(primary({'Vector':{'message':out}}).values()))
        uniform = np.zeros((512,512))
        for key in g.PANELS:
            check = g.mixed(uniform,pool,key)
            for k in ('p1','p5'):
                self.assertAlmostEqual(check[k]['estimate'],.25)

    def test_independent_rank_and_decode(self):
        _,_,pool = synthetic()
        rng = np.random.default_rng(2691)
        x = np.eye(7)[rng.integers(7,size=512)]
        tags = rng.integers(-1,4,size=512)
        actual = g.evaluate(cosine(x),pool,tags)
        _,check = audit269.recount(x,actual,tags)
        self.assertEqual(check['full'], primary({'Vector':{'message':actual}}))
        self.assertLess(actual['full']['intact']['joint']['rate'],
                        actual['full']['intact']['decoded']['rate'])
        actual['strict']['intact']['ties'] += 1
        with self.assertRaises(AssertionError):
            audit269.recount(x,actual,tags)

    def test_direction_and_subset(self):
        z,labels,pool = synthetic()
        known = cosine(z[:512])
        # A learned query key may differ from its gallery key.
        known[g.INTACT[:,0]] = 0
        result = g.evaluate(known,pool,labels)
        self.assertEqual(result['full']['intact']['forward'],.25)
        self.assertEqual(result['full']['intact']['backward'],1.)
        self.assertFalse(primary({'Vector':{'message':result}})['geometry'])
        known[g.INTACT[g.STRICT]] = 0
        result = g.evaluate(known,pool,labels)
        self.assertEqual(result['strict']['intact']['estimate'],.25)
        self.assertGreater(result['full']['intact']['estimate'],.25)
        zero = g.paired(result,result)
        self.assertEqual(zero['full']['ci95'],[0.,0.])

    def test_erased_labels(self):
        self.assertEqual(markers('pony and rabbit')[0],-1)
        self.assertEqual(markers('catapult')[0],-1)
        self.assertEqual(markers('Kitten')[0],0)
        z,_,pool = synthetic()
        y = g.evaluate(cosine(z[:512]),pool,np.full(512,-1))
        self.assertEqual(y['full']['intact']['joint']['gain']['estimate'],0)
        flags = primary({'Vector':{'message':y}})
        self.assertTrue(flags['geometry'])
        self.assertFalse(flags['positive_joint_gain'])

    def test_small_alphabet(self):
        ids = np.arange(4608)%7
        codes = np.stack([ids,(ids+11)%4096],1)
        value = codes[:,0]+4096*codes[:,1]
        wire = ((value[:,None] >> [0,8,16]) & 255).astype('u1')
        v = np.eye(256,dtype='f4')[codes]
        raw = dict(vectors=v[:2560],val_vectors=v[2560:],center=v[2560:].mean(axis=0,dtype='f8'),
                   wire=wire[:2560],val_wire=wire[2560:],codes=codes[:2560],
                   decoded=np.tile(ids[:2560,None],(1,8)))
        self.assertEqual(audit269.messages(raw,'Spread').shape,(2560,2,256))
        raw['wire'][10,0] ^= 1
        with self.assertRaises(AssertionError):
            audit269.messages(raw,'Spread')


if __name__ == '__main__':
    unittest.main()
