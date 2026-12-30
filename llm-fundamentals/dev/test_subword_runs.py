"""F451. Tiny stream tests and exact boundary checks."""
import unittest

import numpy as np

import runstream_probe as probe
import runstream_tree as rt

eq = np.testing.assert_array_equal


def geometry(index):
    """Check node means from descendant records, independently of the merge rules."""
    n = index.n//rt.BLOCK*rt.BLOCK
    if not n:
        return
    order = index.ids[:n//3]
    eq(np.sort(order.ravel()),np.arange(n))
    u = rt.unit(index.key[:n])[order].sum(1)
    for h in range(rt.height(n)+1):
        eq(index.layers[h][:len(u)],rt.units(u).astype('f2'))
        if len(u)%2:
            u = np.vstack((u,np.zeros_like(u[0])))
        u = u[::2]+u[1::2]


class Controls(unittest.TestCase):
    def test_carries(self):
        count = rt.SIZE
        sim = np.random.default_rng(451)
        z = sim.standard_normal((count,128)).astype('f2')
        x = sim.integers(0,4096,(count,128),dtype='u2')
        index = rt.Index('Time')
        for i in range(count):
            work = index.append(x[i],z[i])
            if work:
                n = (i+1)//rt.BLOCK
                # A deferred binary counter has a digit of one or two in each
                # active place. Its least-significant digit is set by parity.
                expected = []
                while n:
                    digit = 2-n%2
                    expected.append(digit)
                    n = (n-digit)//2
                actual = np.trim_zeros(index.count,'b').tolist()
                self.assertEqual(actual,expected)
                starts = list(index.live())
                self.assertEqual(sum(k[1] for k in starts),i+1)
                self.assertEqual([k[0] for k in starts],
                                 np.cumsum([0]+[k[1] for k in starts[:-1]]).tolist())
                eq(index.ids[:index.n//3].ravel(),np.arange(index.n))
        eq(index.text,x)
        eq(index.key,z)
        self.assertEqual(rt.budget(i+1),(1022,192))
        self.assertEqual(rt.budget(i),(1020,575))

    def test_prefixes(self):
        rng = np.random.default_rng(4513)
        z = rng.standard_normal((2800,128)).astype('f2')
        text = rng.integers(0,4096,(2800,128),dtype='u2')
        for arm in rt.ONLINE:
            index = rt.Index(arm,3072)
            for stop in (2,383,384,767,768,1151,1152,1153,2688,2793):
                for j in range(index.n,stop):
                    index.append(text[j],z[j])
                geometry(index)
                v = z[:3]
                _,ids,best = index.search(v,beam=1024)
                eq(np.sort(ids),np.tile(np.arange(stop),(len(v),1)))
                score = (rt.unit(v)[:,None]*z[None,:stop]).sum(-1)
                eq(best,np.argsort(-score,axis=1,kind='stable')[:,:2])
                _,vis,_ = index.search(v)
                self.assertLess(vis.max(),stop)
                self.assertTrue((np.diff(np.sort(vis),axis=1)>0).all())
            eq(index.text[:stop],text[:stop])
            eq(index.key[:stop],z[:stop])

    def test_alignment(self):
        # Reversing all child directions in the second block reverses
        # its triple order. Make one explicit known pairing with no ties.
        bank = rt.Index('Align',1536)
        v = np.random.default_rng(2).normal(size=(384,128)).astype('f2')
        x = np.zeros(128,'u2')
        for row in np.vstack((v,v)):
            bank.append(x,row)
        order = bank.ids[:128].copy()
        bank.ids[128:256] = order[::-1]+384
        for h in range(7):
            width = 128>>h
            bank.layers[h][width:width*2] = bank.layers[h][:width][::-1]
        for row in v:
            count = bank.append(x,row)
        eq(bank.ids[:256:2],order)
        eq(bank.ids[1:256:2],order+384)
        self.assertEqual(count['align'],127)
        geometry(bank)

    def test_limits(self):
        a = dict(keep95=[0],keep90=[0,0],coverage=[-.02,-.05],
                 relative=[0,0],missing=[0,0])
        for k in (None,'keep95','keep90','coverage','relative','missing'):
            r = dict(a)
            if k is None:
                self.assertEqual(probe.decide(r,True),'success')
                self.assertEqual(probe.decide(r,False),'negative')
                continue
            r[k] = [-.1,-.1]
            self.assertEqual(probe.decide(r,True),
                             'inconclusive' if k=='keep90' else 'negative')
            if k in ('relative','missing'):
                r[k] = [-.001,-.001]
                self.assertEqual(probe.decide(r,True),'negative')
                r[k] = [0,-.001]
                self.assertEqual(probe.decide(r,True),'inconclusive')


if __name__=='__main__':
    unittest.main()
