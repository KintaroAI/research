"""F242 layout, score and budget checks without reading experimental data."""
import unittest

import numpy as np
import torch

import audit242
import path_transfer as driver
from story_normalized import Reader


class Tests(unittest.TestCase):
    def test_pages_are_hidden_at_gap_and_width_boundaries(self):
        for gap in (800,1279):
            for page in driver.PAGES:
                for width,pair in [(3,['Tom','Sam']),(4,['Lily','Lucy'])]:
                    for offset in (0,min(124,gap-769)):
                        target = 128*page+offset+1
                        row = dict(pair=pair,first=target-gap-width,target=target)
                        sizes = audit242.coverage(row,driver.search.path.ranges)
                        self.assertEqual(np.array(sizes).shape,(width,width))
                        self.assertGreaterEqual(np.min(sizes),2)
                        row['first']=target-width-1
                        with self.assertRaises(AssertionError):
                            audit242.coverage(row,driver.search.path.ranges)

    def test_fixed_sizes_and_balanced_locations(self):
        self.assertEqual(driver.size(264),256)
        self.assertEqual(driver.size(263),128)
        with self.assertRaises(ValueError):
            driver.size(135)
        source = dict(pair=['Tom','Sam'],first=3,target=806,gap=800)
        for n in (128,256):
            rows = driver.place([source]*(n+8),b' '*(296*8192))
            self.assertEqual(sorted(r['page'] for r in rows[:n]),sorted(driver.PAGES*(n//16)))
            self.assertEqual([r['report_row'] for r in rows[n:]],list(range(288,296)))

    def test_controls_share_budget_and_cover(self):
        m = Reader('Dense')
        z = torch.randn(1,8192,4,3,64)
        positions = [4096,6810,7926]
        bank = driver.search.path.Archive(z,[0]*len(positions),positions)
        checks = {'cost':[]}
        with driver.policies():
            values = {}
            for k,_,_,a,l in driver.dispatch(m,torch.randn(3,256),bank,None,checks):
                values[k] = driver.search.metrics(bank,a,l,[(1024,3)]*3,k)[0]
                audit242.audit236.check_cover(a[0].numpy(),l[0].numpy(),4096)
        self.assertEqual(checks['cost'],[False]*12)
        for key in ('dots','padded','splits','live'):
            self.assertEqual(values['Key4'][key],values['Shift4'][key])
        self.assertLess(values['Key4']['dots'],values['Key32']['dots'])

    def test_strict_threshold_and_both_controls(self):
        rows = [dict(original=i%2,gap=800+i%2*400) for i in range(128)]
        def trial(n,base,shift):
            def fake(count):
                raw = np.tile(np.eye(2),(128,1,1))
                raw[count:]=0
                return raw
            x = {a:fake(k) for a,k in zip(audit242.POLICIES,(100,base,n,shift,108,117))}
            cost = {a:dict.fromkeys(('splits','dots','padded','live','queries','heads'),1)
                    for a in driver.ARMS}
            record,passed = driver.analyze(rows,x,cost)
            self.assertEqual(passed,audit242.decide(rows,record))
            return passed
        self.assertTrue(trial(80,66,65))
        self.assertFalse(trial(79,66,65))
        self.assertFalse(trial(80,74,65))
        self.assertFalse(trial(80,66,74))


if __name__=='__main__':
    unittest.main()
