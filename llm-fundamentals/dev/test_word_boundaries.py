"""F00079 stream construction and decisions without archival inputs."""
import unittest

import numpy as np

import word_boundaries as wb


class TestWords(unittest.TestCase):
    def test_tie(self):
        raw = b'a'*14+b' '+b'b '+b'c'*14+b' '
        np.testing.assert_array_equal(wb.cuts(raw,16,True,32),[0,15,32])
        np.testing.assert_array_equal(wb.cuts(raw,16,False,32),[0,16,32])
        with self.assertRaises(AssertionError):
            wb.cuts(b'a'*28+b' '+b'b'*3,16,True,32)

    def test_word_junctions(self):
        inputs = {k:(b'abcde gh '*8000)[:65536-r-1]+b' ' for k,r in zip('SGH',(2,1,3))}
        for k, v in inputs.items():
            inputs[k] = v[:-2]+b'q '
        for pair in ('SG','SH'):
            for first in pair:
                for width in (32,256):
                    a,ids = wb.join(inputs,pair,width,first,'Fixed')
                    b,labels = wb.join(inputs,pair,width,first,'Words')
                    self.assertEqual(len(a),len(b))
                    self.assertEqual(np.count_nonzero(np.diff(labels)),2*65536//width-1)
                    self.assertEqual(np.count_nonzero(np.diff(ids)),2*65536//width-1)
                    self.assertEqual(pair[labels[0]],first)
                    self.assertEqual(b.count(b'  '),0)
                    for j,k in enumerate(pair):
                        self.assertEqual(np.frombuffer(b,np.uint8)[labels==j].tobytes(),inputs[k])

    def test_grouping(self):
        raw = (b'a'*31+b' '+b'b'*31+b' ')*2048
        labels = np.tile(np.repeat([0,1],32),2048)
        n = len(raw)-8
        carry = np.ones(n)
        age = np.ones(n)
        age[:24] = 2.
        for start in range(32,len(raw),32):
            age[start-8:start] = .75
        values = dict(Carry=carry,Age=age,Equal=carry)
        case, joins = wb.groups(raw,labels,32,'SG','Words',values,age)
        self.assertEqual(len(joins),4095)
        self.assertEqual(case['joins']['space_letter']['count'],4095)
        self.assertEqual(case['groups']['first8']['carry'],.25)
        self.assertEqual(case['groups']['later']['carry'],0.)
        self.assertEqual(case['groups']['initial']['carry'],-1.)
        self.assertEqual(case['groups']['first8']['n'],8*4095)

    def test_verdict(self):
        def stream(value,initial):
            g = dict(carry=value,equal=value)
            return dict(rows=1,switches=1,rate=1,mean=32,
                        groups=dict(all=g,S=g,G=g,first8=dict(carry=initial)))
        data = {'Solo-S':stream(0,0),'Solo-G':stream(0,0)}
        for width in [256,32]:
            for first in 'SG':
                stem = f'SG-{width}-{first}-'
                data[stem+'Fixed'] = stream(.1,.2)
                data[stem+'Words'] = stream(.05,.1)
        v = wb.verdict(data,'SG')
        self.assertTrue(v['passed'] and v['explanation'])
        self.assertEqual(v['sensitivity'],'retained')
        data['SG-32-S-Words']=stream(.001,.01)
        self.assertEqual(wb.verdict(data,'SG')['sensitivity'],'mixed')
        data['SG-32-G-Words']=stream(.001,.01)
        self.assertEqual(wb.verdict(data,'SG')['sensitivity'],'sensitive')
        data['SG-32-G-Fixed']=stream(0.,0.)
        self.assertEqual(wb.verdict(data,'SG')['sensitivity'],'inconclusive')
