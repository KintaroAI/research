"""Checks of F227 decision boundaries, shape, order and paired scores."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import audit217
import audit223
import audit227
import fold_placement as study
from test_prompt_shift import toy_rows


class TestPlacement(unittest.TestCase):
    def test_only_large_budget_decides_and_both_counts_matter(self):
        rows = {s:{a:{g:{'both':100 if a=='Dense' else 80} for g in ('medium','far')}
                   for a in study.ARMS} for s in ('1461','1462')}
        for arm in study.ARMS[1:]:
            for seed in rows:
                for gap in ('medium','far'):
                    changed = deepcopy(rows)
                    changed[seed][arm][gap]['both'] = 79
                    result = study.decide(changed)
                    self.assertEqual(result,audit227.decision(changed))
                    self.assertEqual(result['decision']=='negative',arm=='Fold128')
                    self.assertFalse(result['passed'][arm][gap])
        rows['1461']['Dense']['far']['both'] = 79
        with self.assertRaises(AssertionError):
            study.decide(rows)

    def test_equal_cost_and_late_multiplicities(self):
        with study.front.readers() as fold:
            for arm in study.ARMS[1:]:
                for w in (1,4):
                    study.front.check_layout(8192,w,arm)
                audit223.check_work(8192,arm,fold.work(8192,arm))
            self.assertEqual(fold.work(8192,'Front64'),fold.work(8192,'Fold64'))
            self.assertGreater(fold.work(8192,'Fold128')['total']['rectangles'],
                               fold.work(8192,'Fold64')['total']['rectangles'])

    def test_ties_and_damaged_scores(self):
        self.assertEqual(study.tie_errors(),[0,0])
        rng = np.random.default_rng(227)
        x = rng.standard_normal((256,2,2))
        y = np.array(x)[:,::-1]
        ix = rng.integers(0,128,(5000,128))
        ref = {'scores':y.tolist()}
        timing = dict(seconds=1.,peak_mib=1.)
        rows = toy_rows()
        r = study.shift.record(rows,x,timing,ref,ix)
        audit217.check_record(r,ref,rows,ix)
        r['far']['correct_bits'] += .00001
        with self.assertRaises(AssertionError):
            audit217.check_record(r,ref,rows,ix)

    def test_clock_order_and_capacity_restore(self):
        old = study.names.probe.T
        with study.shift.capacity(8192), study.front.readers() as fold:
            self.assertEqual(study.names.probe.T,8192)
            with study.shift.capacity(2048):
                self.assertEqual(study.names.probe.T,2048)
            self.assertEqual(study.names.probe.T,8192)
            trials = [[dict(arm=a,seconds=i+1,resident=2,peak=4) for a in order]
                      for i,order in enumerate(study.ORDERS)]
            with patch.object(fold,'ORDERS',study.ORDERS):
                summary = fold.speed(trials)
            audit227.clock(dict(trials=trials,summary=summary))
            summary['Fold128']['speedup'] += .1
            with self.assertRaises(AssertionError):
                audit227.clock(dict(trials=trials,summary=summary))
        self.assertEqual(study.names.probe.T,old)


if __name__ == '__main__':
    unittest.main()
