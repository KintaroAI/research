"""F208 tests on synthetic CPU arrays only."""
import unittest
import numpy as np

import attention_replay as a
import attention_menu as m
import audit208 as audit


def sample():
    return np.random.default_rng(208).normal(size=(8192,3,64)).astype('f4')


def reader(z,t):
    pre = a.Prefix(len(z),64)
    pre.extend(z[:t+1,1:])
    return m.Reader(pre,z[t,0])


class Tests(unittest.TestCase):
    def test_route(self):
        z = sample()
        for t in (4157,5437,6717,8125):
            pre = reader(z,t)
            mem = a.Memory(pre.tree)
            cells = a.descent(pre.q,mem,4,parts=8)
            y = a.attend(pre.q,mem,cells,4)[0]
            self.assertLess(max(m.controls(z,t,y)),1e-10)
            self.assertEqual(pre.probes,mem.probes)

    def test_buckets(self):
        rng = np.random.default_rng(208)
        for c in (16,21,25,1024):
            w = 32<<rng.integers(0,6,c)
            scores = rng.uniform(-8,8,c)
            for s in (scores,scores*0):
                table = m.menu(w,s)
                np.testing.assert_array_equal(table.sum(1),np.full(21,8*c))
                np.testing.assert_array_equal(table,audit.options(w,s))
                for j,key in enumerate(m.PROFILES):
                    np.testing.assert_array_equal(table[j],m.profile(key,w,s))
                    flipped = m.profile(key,w,s,reverse=True)
                    np.testing.assert_array_equal(np.sort(flipped),np.sort(table[j]))

    def test_direct(self):
        z = sample()
        t = 8191
        r = reader(z,t)
        q,kv,regions,probes = audit.direct_route(z,t)
        self.assertEqual(probes,r.probes)
        levels = m.menu(r.w,r.s)
        dense = a.dense(q*8,kv)[1]
        blocks,weights,sizes,starts = m.bank(r)
        totals = m.totals(r.base,blocks,levels)
        tv = m.variation(r,weights,sizes,starts,levels,totals[:,0])
        raw,distance,err,brute = audit.raw_score(q,kv,regions,levels,True)
        np.testing.assert_allclose(raw,m.answer(totals),rtol=0,atol=1e-10)
        np.testing.assert_allclose(tv,distance,rtol=0,atol=1e-10)
        parts,best = m.swap(r.base,blocks,dense)
        self.assertLess(m.check_swap(),1e-10)
        self.assertAlmostEqual(best,brute)
        self.assertAlmostEqual(np.square(r.live(parts)-dense).sum(),best)
        self.assertLessEqual(best,err[0]+1e-10)

    def test_reuse(self):
        z = sample()
        r = reader(z,8125)
        levels = m.profile('MassTilt',r.w,r.s)
        expected = r.live(levels)
        # Removing every key that the recovered score replaces must have no effect.
        last = r.x+r.w-r.w//levels
        ids = r.tree.positions(last,r.w//levels)
        r.tree.tree[ids,0] = np.nan
        np.testing.assert_array_equal(r.live(levels),expected)
        with self.assertRaises(ValueError):
            r.live(levels*2)
        with self.assertRaises(ValueError):
            r.live(levels[:-1])
        r.tree.extend(z[8126:8127,1:])
        with self.assertRaises(ValueError):
            r.live(levels)

    def test_ties_and_selection(self):
        val = np.ones((4,128,21))
        self.assertEqual(m.pick(val),dict(Tuned=0,Static=0,Shallow=0))
        val[:,:,14] *= .5
        val[:,:,1] *= .6
        val[:,:,9] *= .7
        self.assertEqual(m.pick(val),dict(Tuned=14,Static=1,Shallow=9))
        z = sample()
        z[:,1] = 0.
        r = reader(z,8191)
        truth = z[:,2].mean(0,dtype=float)
        for key in m.PROFILES:
            np.testing.assert_allclose(r.read(key),truth,atol=1e-10,rtol=0)

    def test_short(self):
        z = sample()
        for t in (0,127,256,512):
            r = reader(z,t)
            self.assertLess(r.c,16)
            np.testing.assert_array_equal(r.read('Time8'),r.read('KeySharp'))


if __name__=='__main__':
    unittest.main()
