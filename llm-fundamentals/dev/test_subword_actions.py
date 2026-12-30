"""F358. Selection, leakage and evaluation checks on small deterministic examples."""
import unittest
import numpy as np

import action_panel as panel
import action_probe as probe


class Words(unittest.TestCase):
    def test_banks(self):
        x=panel.banks()
        self.assertEqual(x.shape,(2,64))
        self.assertEqual(len(set(x.ravel())),128)
        for j,v in enumerate((panel.VERBS,panel.ADJECTIVES)):
            for k,row in enumerate(v.splitlines()):
                self.assertEqual(set(x[j].reshape(2,8,4)[:,k].ravel()),set(row.split()))

    def test_cues(self):
        def check(i,a,b,c):
            parts=[t.encode() for t in (a,' '+b,c)]
            return panel.valid(i,b,a+' '+b+c,1,parts,[0,1,2])
        self.assertTrue(check(0,'She','ran',' towards the hill'))
        self.assertFalse(check(0,'The','ran',' towards the hill'))
        self.assertFalse(check(0,'She','ran',' and jumped'))
        self.assertTrue(check(1,'He was','kind',' today'))
        self.assertFalse(check(1,'It was','kind',' of blue'))
        self.assertFalse(check(1,'It was','kind',' of fun'))
        self.assertFalse(check(1,'She was','happy',' and good'))
        self.assertFalse(check(0,'Then','ran','dom.'))

    def test_wildcards(self):
        rng=np.random.default_rng(3588)
        ids=rng.integers(1000,size=(8,64),dtype='<u2')
        u=ids[0,3:19].copy()
        v=ids[7,-16:].copy()
        w=ids.ravel()[62:78]
        before=ids.copy()
        u[4]=v[11]=5000
        lookup={panel.masked(x,p) for x,p in ((u,4),(v,11),(w,4))}
        markers=[ids[0,7],ids[7,-5],w[4]]
        self.assertEqual(panel.reject(ids,markers,lookup,chunk=15),lookup-{panel.masked(w,4)})
        self.assertEqual(panel.reject(ids.ravel(),markers,lookup,chunk=28),lookup)
        self.assertFalse(panel.reject(ids,[5000],lookup))
        np.testing.assert_array_equal(ids,before)

    def test_donors(self):
        ids=np.zeros((2,24,64,16),'<u2')
        markers=np.arange(1,65,dtype='<u2')
        ids[1,np.arange(24),:,panel.POS]=markers
        ids[1,:,:,0]=np.arange(1536).reshape(24,64)
        natural,neutral,edited=panel.render(dict(ids=ids,markers=[None,markers],neutral=[None,100]),1)
        self.assertEqual(edited.shape,(64,768,16))
        np.testing.assert_array_equal(edited[1,:,0],panel.DONORS)
        self.assertEqual(int((natural==neutral).sum()),1536*15)
        self.assertTrue((edited[1,:384,4]==2).all())
        self.assertTrue((edited[1,384:,11]==2).all())


class Measures(unittest.TestCase):
    def test_decisions(self):
        probe.controls()

    def test_episodes(self):
        _,y=probe.placement.design()
        rng=np.random.default_rng(3587)
        x=rng.normal(size=(1536,15))
        v=probe.rounds(x)
        result,raw=probe.singles(v,probe.pairs(y))
        for j in (0,1,22,201):
            opposite=(v.argmax(2)+np.repeat([32,0],32))
            hits=y[j,opposite]==y[j]
            if j:
                self.assertAlmostEqual(hits.mean(),raw['null'][j-1])
            else:
                self.assertAlmostEqual(hits.mean(),result['hit'])
                np.testing.assert_allclose(hits.reshape(2,-1).mean(1),result['positions'])

    def test_shift(self):
        x=np.random.default_rng(3586).normal(size=(24,64,32))
        offset=np.zeros((24,1,32))
        offset[1:,0,0]=np.arange(23)
        np.testing.assert_array_equal(probe.rounds((x+offset).reshape(1536,32)),
                                      probe.rounds(x.reshape(1536,32)))

    def test_lexical(self):
        words=panel.banks()[0]
        a=probe.spelling(words)
        self.assertEqual(len(np.unique(a,axis=0)),64)
        x=np.tile(np.arange(4),(5,4))
        b=probe.bags(x)
        np.testing.assert_array_equal(b.sum(1),[4]*5)


if __name__=='__main__':
    unittest.main()
