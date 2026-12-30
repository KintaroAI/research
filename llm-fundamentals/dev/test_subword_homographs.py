"""F363. Verify the sampling design, independent votes and word-level null."""
import unittest
import numpy as np
import sense_panel as panel
import sense_probe as probe


class Cases(unittest.TestCase):
    def test_stems(self):
        a=panel.roots(dict(word='bow',text='Her bow was wrapped around the gift.'))
        b=panel.roots(dict(word='bow',text='The gifts have a bow on top.'))
        self.assertTrue('gift' in (a&b))
        self.assertFalse({'bow','the'}&(a|b))

    def test_choose(self):
        rows=[[dict(word='bow',text='bow '+chr(98+i)*5) for i in range(12)] for _ in range(2)]
        result=panel.choose(rows,['1'*12,'1'*12])
        self.assertEqual(len(result),16)
        for i in range(0,len(result),4):
            a,b,c,d=map(panel.roots,result[i:i+4])
            self.assertFalse((a|b)&(c|d))
        self.assertFalse(panel.choose(rows,['1'*7,'1'*12]))
        for x in rows[0]:
            x['text']='bow gift'
        self.assertFalse(panel.choose(rows,['1'*12,'1'*12]))

    def test_scan(self):
        a=np.arange(128,dtype='<u2')
        wanted=set(map(bytes,(a[:16],a[-16:],a[52:68])))
        ids=dict(first=7,last=119,middle=59)
        self.assertEqual(panel.scan(a,ids,wanted),wanted)
        self.assertEqual(panel.scan(a.reshape(2,64),ids,wanted),wanted-{bytes(a[52:68])})

    def test_slot(self):
        self.assertEqual(panel.slots('bow','He put a',' on the box'),0)
        self.assertEqual(panel.slots('bow','He put a',' on the arrow'),1)
        self.assertIsNone(panel.slots('bow','He put a',' arrow on the box'))
        self.assertEqual(panel.slots('watch','time to',' the cat'),1)


class Measure(unittest.TestCase):
    def test_corners(self):
        probe.controls()

    def test_flip(self):
        sim=np.random.default_rng(3633).normal(size=(8,4,2,2))
        scores,z=probe.summary(sim)
        self.assertEqual(scores['rate'],z['null'][0])
        for i,bits in enumerate(probe.FLIPS):
            damaged=sim.copy()
            damaged[bits]=damaged[bits,:,:,::-1]
            hit=np.diagonal(probe.votes(damaged),axis1=-2,axis2=-1)
            self.assertEqual(hit.mean(),z['null'][i])

    def test_shortcuts(self):
        x=np.arange(128*16).reshape(128,16)
        x[:,7]=9998
        z=x.copy()
        z[:,7]=9999
        values=probe.shortcuts(x,z)
        self.assertEqual(probe.summary(probe.distances(values['Marker']))[0]['rate'],.5)
        np.testing.assert_array_equal(probe.distances(values['Bag-Natural']),
                                      probe.distances(values['Bag-Context']))

    def test_secondary(self):
        v={k:dict(rate=.5) for k in probe.SHORTCUTS}
        for arm in probe.ARMS:
            for kind in probe.VIEWS:
                v[arm+'-Key-'+kind]=dict(rate=.5,ways=[.9,.95],greater=8,p=.01)
        v['Paired-Key-Change']['rate']=.7
        self.assertEqual(probe.decide(v,'Key','Change')['decision'],'success')
        for k in ('Paired-Key-Context','Unpaired-Key-Natural','Previous'):
            v[k]['rate']=.66
            self.assertEqual(probe.decide(v,'Key','Change')['decision'],'negative')
            v[k]['rate']=.5


if __name__=='__main__':
    unittest.main()
