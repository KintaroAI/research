"""F233. Synthetic threshold, attention wiring, coverage and independent arithmetic checks."""
import unittest

import numpy as np
import torch

import audit233
import fold_depth as d
from story_normalized import Reader


def prompts():
    rows = []
    for i in range(256):
        offset = 127 if i==156 else 0
        first = (16+i%32)*128+offset
        gap = 300 if i<128 else 640 if i<=156 else 812 if i<200 else 1050
        rows.append(dict(target=first+3+gap,first=first,page=first//128,gap=gap,
                         group=2 if i<128 else 3,original=i%2,pair=['Max','Ben'],
                         prefix_counts=[0,0]))
    return rows


class DepthTests(unittest.TestCase):
    def test_decision(self):
        d.synthetic()
        with self.assertRaises(AssertionError):
            d.decision(0,0,0,0)
        self.assertFalse(d.decision(-6,39,35,50))

    @torch.inference_mode()
    def test_trace_and_controls(self):
        torch.manual_seed(233)
        m = Reader('Dense').eval()
        x = torch.randint(0,256,(1,1024))
        with d.front.readers():
            for arm in d.ALL:
                with d.trace(arm,x.size(1)):
                    actual = d.install(m,arm)(x)
                if arm in d.CONTROL:
                    torch.testing.assert_close(actual,d.fold.install(m,d.CONTROL[arm])(x),atol=0,rtol=0)
                self.assertTrue(all(len(layer.qkv._forward_hooks)==1 for layer in m.layers))
            with self.assertRaises(AssertionError), d.trace('FFFD',1024):
                d.install(m,'DDDF')(x)
            with self.assertRaises(ValueError):
                d.install(m,'FFFFF')

    def test_cover(self):
        rows = prompts()
        groups = d.coverage(rows)
        audit233.check_groups(groups)
        self.assertTrue(groups[155]['whole'])
        self.assertFalse(groups[156]['whole'])
        self.assertEqual(groups[156]['where'],'singleton')
        self.assertEqual(groups[157]['where'],'older')
        groups[156]['where']='older'
        with self.assertRaises(AssertionError):
            audit233.check_groups(groups)

    def test_audit(self):
        rows = prompts()
        groups = d.coverage(rows)
        results = {}
        with d.front.readers():
            for i,arm in enumerate(d.ALL):
                wins = {'FFFF':50,'DDDD':100,'FFFD':90,'DDDF':89}.get(arm,60)
                raw = np.tile(np.eye(2)-3,(256,1,1))
                raw[128+wins:] = raw[128+wins:,::-1]
                windows = np.linspace(.7,.85+i*.01,32)
                results[arm] = dict(**d.scatter.record(rows,raw),slots=d.slots(arm),
                                    text=dict(windows=windows.tolist(),bpb=float(windows.mean())))
        summary = d.details(rows,groups,results)
        self.assertTrue(audit233.check_start(groups,results,summary))
        summary['arms']['FFFD']['far']['recovered'] += 1
        with self.assertRaises(AssertionError):
            audit233.check_start(groups,results,summary)


if __name__=='__main__':
    unittest.main()
