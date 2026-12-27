"""F00083 stream, matching and decision checks without archive inputs."""
import unittest

import numpy as np

import within_text as wt
import check_within_text as check


class TestWithin(unittest.TestCase):
    @staticmethod
    def texts():
        return {'S':b'aaaaaa '*9362,'G':b'xx '*21843,'H':b'ccc '*16383}

    def test_midpoint_tie(self):
        raw = b'a'*32766+b' '+b'x '+b'c'*32765+b' '
        self.assertEqual(wt.split(raw),32767)

    def test_visits(self):
        texts = self.texts()
        for pair in ('SS','GS','SH'):
            for first in (0,1):
                for width in (32,256):
                    for rule in ('Fixed','Words'):
                        raw,ids,cuts,mid = wt.visits(texts,pair,width,first,rule)
                        self.assertEqual(len(cuts),65536//width-1)
                        self.assertEqual(ids[0],wt.identity(pair[first],
                            wt.split(texts[pair[first]]) if first else 0))
                        self.assertEqual(mid.any(),rule=='Fixed')
                        self.assertEqual(len(raw),len(ids))
                        if rule=='Words':
                            self.assertTrue(all(raw[j-1]==32 and raw[j]!=32 for j in cuts))
                        for i in (0,1):
                            lane = wt.SOURCES.index(pair[i])
                            a = int(ids[0 if i==first else cuts[0]])
                            self.assertEqual(a//65536,lane)

    def test_warmup_indices(self):
        pieces = [(b'a'*19,41,False),(b'b'*12,20,True),(b'c'*18,60,False)]
        ids,starts,fragments,lengths,groups = check.block_indices(pieces)
        self.assertEqual(len(ids),49)
        np.testing.assert_array_equal(ids[8:][groups['all']],np.r_[49:60,20:32,60:78])
        np.testing.assert_array_equal(ids[8:][groups['first']], [20,60])
        np.testing.assert_array_equal(ids[8:][groups['later']],np.r_[28:32,68:78])
        np.testing.assert_array_equal(starts,[19,31])
        np.testing.assert_array_equal(fragments,[True,False])
        np.testing.assert_array_equal(lengths,[19,12,18])

    def test_original_cuts(self):
        texts = self.texts()
        raw,ids,edges,mid = wt.visits(texts,'SG',32,0,'Fixed')
        self.assertTrue(mid[0])
        self.assertTrue(any(not x for x in mid))
        for k,j in enumerate(edges):
            p,left = divmod(int(ids[j-1]),65536)
            q,right = divmod(int(ids[j]),65536)
            a,b = texts[wt.SOURCES[p]],texts[wt.SOURCES[q]]
            fragment = (left+1<len(a) and b' ' not in a[left:left+2]) or (
                right>0 and b' ' not in b[right-1:right+1])
            self.assertEqual(fragment,mid[k])

    def test_control(self):
        texts = self.texts()
        cases,ids = {},{}
        for pair in ('SS','GG','SG','GS'):
            raw,pos,edges,mid = wt.visits(texts,pair,32,1,'Words')
            n = len(raw)-8
            carry = np.ones(n)
            age = carry.copy()
            idx = edges[:,None]-8+np.arange(8)
            age[idx] = .5
            costs = dict(Carry=carry,Age=age,Equal=carry)
            cases[pair],ids[pair] = wt.measure(raw,pos,edges,mid,costs,carry)
        match = wt.control(cases,ids,'SG')
        for arm in ('Within','Across'):
            self.assertEqual(match[arm]['groups']['first8']['carry'],.5)
            self.assertEqual(match[arm]['groups']['later']['carry'],0.)
            self.assertEqual(match[arm]['rows'],len(texts['S'])+len(texts['G'])-16)
        ids['GS']['later'][0] += 1
        with self.assertRaises(AssertionError):
            wt.control(cases,ids,'SG')

    def test_gate(self):
        scores = {(w,j,r):dict(all=.02,first8=.05) if r=='Fixed' else dict(all=0.,first8=-.1)
                  for w in (32,256) for j in (0,1) for r in wt.wb.KINDS}
        self.assertTrue(wt.decisions(scores)['passed'])
        scores[32,0,'Words']['all'] = .01
        self.assertFalse(wt.decisions(scores)['sensitive'])
        scores[256,1,'Fixed']['first8'] = 0.
        self.assertIsNone(wt.decisions(scores)['sensitive'])
        self.assertFalse(wt.decisions(scores)['benefit'])
