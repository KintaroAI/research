"""F286. Synthetic controls without fitting an encoder or dictionary."""
import unittest
import numpy as np

import keyrate_codec as codec
import keyrate_probe as probe
import audit286 as audit


def controls(cuda=False):
    ids = np.arange(4096,dtype='u2').reshape(-1,2)
    packet = codec.pack(ids)
    np.testing.assert_array_equal(packet[0],[0,16,0])
    np.testing.assert_array_equal(codec.unpack(packet),ids)
    rng = np.random.default_rng(2860)
    x = rng.standard_normal((16,512))
    projection = codec.projection()
    for m in codec.GROUPS:
        dims = 512//m
        rows = codec.partition(x,m)
        c = codec.initial(rows,8)
        np.testing.assert_array_equal(c,codec.initial(rows,8))
        assert all(len(np.unique(a,axis=0))==8 for a in c)
        # A tie at 1 goes to the first of two centers. Keep an unoccupied third.
        parts = np.zeros((m,4,dims),dtype='f4')
        parts[...,0] = [0,1,2,3]
        old = np.zeros((m,3,dims),dtype='f4')
        old[...,0] = [0,2,9]
        codes = codec.nearest(parts,old)
        np.testing.assert_array_equal(codes,np.tile([0,0,1,1],(m,1)))
        if cuda:
            np.testing.assert_array_equal(codes,codec.nearest_gpu(parts,old))
        changed,dist = codec.update(parts,old,codes)
        np.testing.assert_array_equal(changed[...,0],np.tile([.5,2.5,9],(m,1)))
        assert dist==.5*m
        book = np.ones((m,4096,dims),dtype='<f2')
        book[:,:,0] = np.arange(4096)/4096
        original = np.resize(ids,(16,m))
        wire = codec.pack(original)
        assert wire.nbytes==16*(3*m//2)
        expected = codec.normalize(book[np.arange(m),original].astype(float).reshape(16,512))
        original.fill(0)
        decoded,symbols = codec.read(wire,book)
        assert symbols.any()
        np.testing.assert_array_equal(decoded,expected)
        sketch = codec.signs(x,projection,m*12)
        assert sketch.nbytes==wire.nbytes
        _,signs = codec.read(sketch)
        np.testing.assert_array_equal(signs,(x@projection)[:,:m*12]>=0)
    labels = dict(truth=np.array([[0,1,2,3]]),rival=np.array([[1,0,3,2]]),
                  exact=np.ones((1,4),dtype=bool))
    sim = np.eye(4)[None]
    assert probe.gallery.evaluate(sim,labels)['two']['estimate']==1
    ties = probe.gallery.evaluate(sim*0,labels)
    assert ties['two']['estimate']==.5 and ties['four']['estimate']==.25
    assert probe.gallery.evaluate(sim[:,:,[1,0,3,2]],labels)['two']['estimate']==0


class TestKeys(unittest.TestCase):
    def test_fixtures(self):
        controls()

    def test_concentration(self):
        w = np.zeros((32,3),dtype='u1')
        x,ids = codec.read(w)
        a = probe.describe(w,x,ids)
        self.assertEqual(a['occupancy']['constant'],24)
        self.assertTrue(a['collapsed'])
        self.assertEqual(a['top'],1.)
        with self.assertRaises(AssertionError):
            codec.normalize(np.zeros_like(x))

    def test_geometry(self):
        rng = np.random.default_rng(2861)
        sim = rng.standard_normal((16,4,4))
        self.assertAlmostEqual(probe.correlation(sim,sim+17.),1.)
        self.assertAlmostEqual(probe.correlation(sim,-sim),-1.)
        self.assertEqual(probe.correlation(sim,sim*0),0.)
        labels = dict(truth=np.array([[0,1,2,3]]),rival=np.array([[1,0,3,2]]),
                      exact=np.ones((1,4),dtype=bool))
        self.assertEqual(probe.agreement(np.eye(4)[None],np.zeros((1,4,4)),labels),
                         dict(two=.5,exact_two=.5,four=.25))

    def test_storage(self):
        for size in (3,12,48):
            table = 4194304
            data = probe.costs(size,table,0)
            n = data['break_even']
            self.assertLess(n*size+table,n*1024)
            self.assertGreaterEqual((n-1)*size+table,(n-1)*1024)
            self.assertGreater(data['index'],2560*1024)

    def test_independent_bytes(self):
        rng = np.random.default_rng(286)
        x = codec.normalize(rng.standard_normal((12,512)))
        proj = codec.projection()
        for m in codec.GROUPS:
            book = (rng.standard_normal((m,4096,512//m))/24).astype('<f2')
            symbols = codec.nearest(codec.partition(x,m),book)
            for packet,c in [(codec.pack(symbols.T),book),(codec.signs(x,proj,m*12),None)]:
                y,ids = codec.read(packet,c)
                z,ref = audit.decode(packet,x,c,proj)
                np.testing.assert_array_equal(ids,ref)
                np.testing.assert_allclose(y,z,atol=1e-13)
                rec = probe.describe(packet,y,ids)
                audit.usage(ids,rec['occupancy'])
                audit.spread(packet,z,rec)

    def test_independent_votes(self):
        rng = np.random.default_rng(286)
        t = np.stack([rng.permutation(4) for _ in range(6)])
        r = t[:,[1,0,3,2]]
        exact = np.tile([True,True,False,False],(len(t),1))
        exact[0]=False
        labels = dict(truth=t,rival=r,exact=exact)
        a,b = [rng.integers(0,3,size=(len(t),4,4)).astype(float) for _ in range(2)]
        baseline = probe.gallery.evaluate(a,labels)
        record = probe.record(b,a,labels,{})
        votes,_ = audit.votes(a,(t,r,exact),baseline)
        audit.votes(b,(t,r,exact),record['score'],votes,record['agreement'])

    def test_thresholds(self):
        def record():
            z = dict(estimate=.65,forward=.7,backward=.6)
            return {s:dict(score=dict(two=z),correlation=.8,spread=dict(q=dict(collapsed=False)),
                           paired=dict(Raw={k:dict(ci95=[-.049,0.]) for k in ('two','four')}))
                    for s in ('hard','random')}
        raw,test = record(),record()
        self.assertTrue(all(probe.gate(test,raw).values()))
        test['random']['paired']['Raw']['four']['ci95'][0] = -.05
        self.assertFalse(probe.gate(test,raw)['random_retained'])
        test['hard']['score']['two']['estimate'] = .6
        self.assertFalse(probe.gate(test,raw)['useful'])
        raw['hard']['spread']['q']['collapsed'] = True
        self.assertFalse(probe.gate(test,raw)['raw'])


if __name__=='__main__':
    unittest.main()
