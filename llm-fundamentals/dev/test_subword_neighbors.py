"""F290. Synthetic controls for both orientations, ties and intervention indexing."""
import unittest
from hashlib import sha256
import io
import audit290
import numpy as np

import neighbor_probe as probe


def fixture():
    label = np.arange(336)%4
    x = np.tile(np.eye(4)[label],(11,1,1))
    x[1] = 0
    for j in range(4):
        x[4+j] = np.eye(4)[j]
    mask = np.ones((42,2,4,42),dtype=bool)
    mask &= np.arange(42)[None,None,None,:]%2==np.arange(42)[:,None,None,None]%2
    return x,dict(pool=mask,ids=np.zeros((11,336,16),dtype='u2'))


def controls():
    x,p = fixture()
    sim,views = probe.scores(x)
    records,nearest = probe.measure(sim,views,p,p['ids'][0])
    assert records['full']['intact']['estimate']==1.
    assert records['strict']['intact']['joint_gain']['estimate']==.75
    assert records['full']['fixed']['estimate']==1.
    assert records['full']['pool']['p5']['estimate']==1.
    assert (nearest%4==np.arange(336)[:,None]%4).all()
    assert records['full']['neutral']['estimate']==.25
    reverse = probe.scores(sim=sim[:,::-1])[1]['intact']
    assert probe.matched(reverse)['estimate']==0.
    constant = np.zeros_like(sim)
    constant[:,::4] = 1
    record = probe.matched(probe.scores(sim=constant)[1]['intact'])
    assert record['estimate']==.25 and record['families']==[1.,0.,0.,0.]


class Tests(unittest.TestCase):
    def test_known_scores(self):
        controls()

    def test_missing_detail(self):
        x,p = fixture()
        bad = np.ones_like(p['ids'][0])
        sim,views = probe.scores(x)
        rec,_ = probe.measure(sim,views,p,bad)
        self.assertEqual(rec['full']['intact']['joint_gain']['estimate'],0.)
        self.assertEqual(rec['full']['intact']['joint']['estimate'],0.)

    def test_pool_ties(self):
        _,p = fixture()
        sim = np.zeros((336,336))
        out,nearest = probe.pool(sim,p['pool'],42)
        self.assertAlmostEqual(out['p5']['estimate'],.25)
        self.assertAlmostEqual(out['p1']['estimate'],.25)
        self.assertTrue((nearest//4%2!=np.arange(336)[:,None]//4%2).all())

    def test_masked_positions(self):
        x,_ = fixture()
        x[3] = np.roll(x[3],1,axis=1)
        sim,views = probe.scores(x)
        self.assertEqual(probe.matched(views['same'])['estimate'],0.)
        self.assertEqual(probe.matched(views['intact'])['estimate'],1.)

    def test_cpu_recount(self):
        x,p = fixture()
        for data in (x,np.random.default_rng(2901).standard_normal(x.shape)):
            sim,mat = probe.scores(data)
            text = p['ids'][0].copy()
            text[::3] = 1
            rec,order = probe.measure(sim,mat,p,text)
            wire = data.reshape(3696,-1)
            rec['spread'] = probe.spread(wire,wire)
            center = np.zeros(data.shape[-1])
            payload = io.BytesIO()
            np.savez(payload,wire=wire,center=center,sim=sim,nearest=order,**mat)
            class Files:
                def __truediv__(self,name):
                    return io.BytesIO(payload.getvalue())
            audit290.check_view(Files(),'Synthetic',dict(views=dict(Synthetic=rec)),
                                p,(text==0).all(1),None,{'Synthetic':sha256(center).hexdigest()},None)

    def test_balanced_draws(self):
        for n in (20,42):
            index = probe.draws(n)
            self.assertEqual(index.shape,(5000,n))
            self.assertTrue(((index%2).sum(1)==n//2).all())
            self.assertEqual(probe.interval(np.arange(n)%2)['ci95'],[.5,.5])


if __name__=='__main__':
    unittest.main()
