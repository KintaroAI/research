"""F235 CPU tests. Include partial sweeps, extreme offsets and corrupted inputs."""
import unittest

import numpy as np

import audit235
import deep_names as d


def dataset(n):
    rows,texts = [],[]
    for i in range(n+8):
        name = ['Max','Ben'][i%2]
        gap = [1281,1282,1408,1640][i%4]
        text = name+' '*gap+name
        texts.append(text)
        rows.append(dict(first=0,target=gap+3,gap=gap,pair=['Max','Ben'],original=i%2,
                         doc=d.corpus.canonical(text).hex()))
    report = b'X'*(456*8192)
    return d.place(rows,report),texts,report


class DeepNameTests(unittest.TestCase):
    def test_size_and_draws(self):
        for k,n in [(72,64),(103,64),(104,96),(135,96),(136,128)]:
            self.assertEqual(d.report_size(k),n)
            rows = dataset(n)[0][:-8]
            draw = d.draws(rows)
            self.assertEqual(draw.shape,(5000,n))
            self.assertTrue((np.array([r['page'] for r in rows])[draw]==
                             np.repeat(np.arange(20,52),n//32)).all())
        with self.assertRaises(ValueError):
            d.report_size(71)

    def test_packing(self):
        rows,texts,report = dataset(96)
        self.assertTrue(all(r['offset']==0 for r in rows if r['gap']==1281))
        packed = d.pack(rows,texts,report)
        for index in (0,rows[0]['first'],rows[0]['target'],8191):
            old = packed[0,0,0,index]
            packed[0,0,0,index]^=1
            with self.assertRaises(AssertionError):
                audit235.prompts(rows,texts,report,packed)
            packed[0,0,0,index] = old

    def test_hidden(self):
        rows = dataset(128)[0]
        with d.window.policies():
            coverage,legal = d.maps(rows)
        audit235.check_coverage(rows,coverage,legal)
        coverage[0][0][0][0]=1
        with self.assertRaises(AssertionError):
            audit235.check_coverage(rows,coverage,legal)
        rows[0]['first']+=1
        rows[0]['gap']-=1
        with self.assertRaises(AssertionError),d.window.policies():
            d.maps(rows)

    def test_threshold(self):
        rows = dataset(64)[0][:-8]
        ideal = np.tile(np.eye(2)-2,(64,1,1))
        for k,passed in [(52,True),(51,False)]:
            mixed = ideal.copy()
            mixed[k:] = ideal[k:,::-1]
            values = {a:d.record(rows,mixed if a=='Recent' else ideal) for a in d.ARMS}
            status = d.summarize(rows,dict.fromkeys(d.SEEDS,values))
            self.assertEqual(status['decision']=='success',passed)
            self.assertFalse(status['benefit'])
            vs = status['starts']['1461']['vs']['Recent-Dense']
            audit235.check_delta(rows,mixed,ideal,vs)
            vs['gain']+=1
            with self.assertRaises(AssertionError):
                audit235.check_delta(rows,mixed,ideal,vs)


if __name__=='__main__':
    unittest.main()
