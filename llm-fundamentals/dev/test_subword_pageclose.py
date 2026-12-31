"""F460. Exercise fixed closures, eligibility and both decision boundaries."""
import unittest

import numpy as np

import pageclose_panel as p
import pageclose_index as index
import pageclose_probe as probe
import runstream_tree as rt
from test_subword_runs import geometry

eq = np.testing.assert_array_equal


class Controls(unittest.TestCase):
    def test_prefix(self):
        r = np.random.default_rng(4609)
        x = r.integers(0,10000,(12289,128),dtype='u2')
        z = r.normal(size=x.shape).astype('f2')
        rows = []
        for arm in ('Half','Cap'):
            state = index.make(arm)
            for n in (383,385,3071,3072,3073,6144,6145,12288,12289):
                for i in range(state.n,n):
                    cost = state.append(x[i],z[i])
                if n==12288:
                    self.assertEqual(cost['published'],4 if arm=='Cap' else 3)
                geometry(state)
                eq(state.text[:n],x[:n])
                eq(state.key[:n],z[:n])
                _,visits,final = state.search(z[:2],beam=8192)
                eq(np.sort(visits),np.tile(np.arange(n),(2,1)))
                score = (rt.unit(z[:2])[:,None]*z[:n]).sum(-1)
                eq(final,np.argsort(-score,kind='stable')[:,:2])
            rows.append(state.ids[:12288//3].copy())
        self.assertFalse(np.array_equal(*rows))

    def test_views(self):
        rows = {(wave,k):dict(order=np.arange(wave*384).reshape(-1,3))
                for wave in p.STOPS for k in p.ARMS}
        # The last four chunks are globally regrouped only in Catch.
        for wave in (52,60):
            start = (wave-4)*128
            rows[wave,'Catch']['order'][start:] = rows[wave,'Catch']['order'][start:][::-1]
        index.check_views(rows)
        self.assertEqual(index.same(60),[])
        for wave in (52,56,60,64):
            key = 'Half' if wave==52 else 'Cap'
            value = rows[wave,key]['order']
            value[0,0] += 1
            with self.assertRaises(AssertionError):
                index.check_views(rows)
            value[0,0] -= 1

    def test_local(self):
        def row():
            return dict(coverage=[.05,.01],delta=[.001,.0003],relative=[0,0],missing=[0,0])
        r = dict(affected=row(),earlier=row(),all=row())
        r['earlier']['coverage'] = [-.02,-.05]
        self.assertEqual(probe.decision(r),'success')
        tests = [('affected','coverage',.049,0),('affected','delta',0.,0),
                 ('affected','coverage',0.,1),('affected','delta',0.,1),
                 ('earlier','coverage',-.051,1),('earlier','coverage',-.021,0),
                 ('all','relative',-.001,0),('all','missing',-.001,1)]
        for key,field,value,i in tests:
            v = r[key][field]
            old = v[i]
            v[i] = value
            self.assertEqual(probe.decision(r),'inconclusive' if i else 'negative')
            v[i] = old
        import test_subword_runs
        test_subword_runs.Controls().test_limits()

    def test_copies(self):
        for n in (1792,1920):
            x = np.arange(n)
            for rev in (False,True):
                ix = p.order(n,rev)
                a = x[ix]
                eq(p.restore(a,ix,n),x,strict=True)
                self.assertNotEqual(a.mean(),x.mean())
                a[-1] += 1
                with self.assertRaises(AssertionError):
                    p.restore(a,ix,n)


if __name__=='__main__':
    unittest.main()
