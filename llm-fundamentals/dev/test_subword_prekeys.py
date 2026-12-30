"""F365 synthetic budget and scoring checks with inherited F360 and F352 tests."""
import unittest

import numpy as np

import audit365
import prekey_index as index
import prekey_probe as probe
import suffix_probe
from test_subword_longrecall import Long,StoryBank

eq = np.testing.assert_array_equal


class Prekeys(unittest.TestCase):
    def test_prior_record_and_excerpt_axes(self):
        positions = np.arange(120).reshape(3,4,10)
        eq(probe.archived_first(positions,2),np.arange(0,80,10))
        with self.assertRaises(AssertionError):
            probe.archived_first(positions.reshape(-1,10),2)

    def test_chunk_mean_and_permutation(self):
        rng = np.random.default_rng(73)
        for n in (4,6):
            x = rng.normal(size=(32,n,128)).astype('<f2')
            a = index.pool(x)
            eq(a,index.pool(x[:,::-1]))
            b = index.signs(a)
            m,s = audit365.vector(dict(pieces=x,mean=a,bits=b),n)
            np.testing.assert_allclose(m,index.unit(a),rtol=0,atol=1e-14)
            assert b.nbytes==48*len(x)
            eq(s,index.tree.directions(b))
        with self.assertRaises(AssertionError):
            index.pool(x[:,:5])

    def test_sign_projection(self):
        keys = np.random.default_rng(93).normal(size=(16,128)).astype('<f2')
        larger = np.pad(keys.astype('f8'),((0,0),(0,384)))
        eq(index.signs(keys),suffix_probe.signs(index.unit(larger)))

    def test_tie_order_and_zero_failure(self):
        x = np.eye(128,dtype='<f2')
        eq(index.scan(x,x[:1]),[[0,1,2,3]])
        with self.assertRaises(AssertionError):
            index.unit(np.zeros((4,128)))

    def test_independent_dense_and_tree(self):
        rng = np.random.default_rng(781)
        p = rng.normal(size=(384,128)).astype('<f2')
        q = p[rng.permutation(384)[:32]]
        z = index.build(p)
        path,leaf,rank = index.search(z,p,q)
        trace = {k:v[None] for k,v in zip(('layout','summary','path','leaf'),(*z,path,leaf),strict=True)}
        plain = audit365.floating(trace,index.unit(p),index.unit(q),0)
        eq(plain,rank)
        eq(path.shape,(32,126))
        eq(leaf.shape,(32,48))
        for a,b in [(p,q),(index.signs(p),index.signs(q))]:
            bank = index.build(a)
            known = index.scan(a,b)
            eq(index.search(bank,a,b,128)[-1],known)
            vectors = index.tree.directions if a.dtype==np.uint8 else index.unit
            eq(audit365.all_scores(vectors(a),vectors(b)),known)
            eq(a[known[:,0]],b)
            eq(index.search(bank,a,b[::-1])[-1],index.search(bank,a,b)[-1][::-1])

    def test_cost_includes_nodes(self):
        f,s = [index.footprint(24576,flag) for flag in (False,True)]
        assert f['bytes_per_leaf']>s['bytes_per_leaf'] and f['total']<s['total']
        assert f['total']==24576*260+16382*256
        assert s['total']==13859328

    def test_lost_source(self):
        a,b,m = np.array([[0,1,0,1],[1,1,0,0],[0,1,0,1]],dtype=bool)
        detail = probe.join(a,b,m)
        assert detail['shared']==1 and detail['union']==3
        assert detail['added']==detail['displaced']==1
        with self.assertRaises(AssertionError):
            probe.join(a,b,~m)

    def test_gate(self):
        self.assertEqual(probe.check(),8)
        self.assertEqual(probe.decision({k:dict(estimate=v,ci95=[v,v]) for k,v in
           zip(('coverage','saved','over_rare','harm'),(.01,.005,0.,.001))}),'negative')


if __name__=='__main__':
    unittest.main()
