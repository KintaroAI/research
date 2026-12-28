"""F138 synthetic tests for joint invocation and release."""
import unittest

import numpy as np

from invite_release import invite, combine, summarize, RULES
from release_page import render
from verify_invite_release import sequential, check_scores, check_page


class Joint(unittest.TestCase):
    def setUp(self):
        self.raw = np.zeros((1012,128,2),np.float32)
        self.writes = np.arange(1024)%2
        self.training = np.ones((1024,32,2))
        self.mask = np.arange(1012)%2 == 0

    def check(self, busy):
        rows = combine(self.raw,busy,self.mask)
        expected = sequential(self.raw,busy,self.mask)
        check_scores({'rules':summarize(rows)}, rows, expected)
        return rows

    def test_tail_and_strict(self):
        self.training.fill(0)
        self.raw[1,1,0] = 1
        self.raw[2,1,1] = 3
        busy, cutoff, calls = invite(self.writes,self.training,self.raw[:,:32])
        self.assertEqual((busy,cutoff),(0,0))
        self.assertEqual(np.flatnonzero(calls).tolist(),[1])
        self.writes[0] = 1
        busy, _, calls = invite(self.writes,self.training,self.raw[:,:32])
        self.assertEqual(busy,1)
        self.assertEqual(np.flatnonzero(calls).tolist(),[2])

    def test_losing_prefix_counts(self):
        self.training[1,:,0] = 30
        busy, cutoff, _ = invite(self.writes,self.training,self.raw[:,:32])
        self.assertEqual(busy,0)
        self.assertGreater(cutoff,2.0)

    def test_no_invitation(self):
        self.mask[:] = False
        self.raw[:,32:,1] = 3
        rows = self.check(1)
        for j in (1,4,5):
            self.assertTrue((rows[j]['bpc']>4).all())
            self.assertTrue((rows[j]['forecasts']==128).all())

    def test_full_invitation(self):
        self.mask[:] = True
        self.raw[:,32,1] = 9
        rows = self.check(0)
        for a,b in [(0,1),(2,4),(3,5)]:
            np.testing.assert_array_equal(rows[a],rows[b])

    def test_crossing_and_reversal(self):
        self.raw[:,1,0] = 2
        self.raw[:,32,1] = 8
        self.raw[:,40,0] = 17
        rows = self.check(0)
        self.assertEqual(rows[4,0]['dual'],9)
        self.assertEqual(rows[4,0]['forecasts'],169)
        self.assertEqual(rows[5,0]['forecasts'],160)
        self.assertEqual(rows[4,1]['forecasts'],128)

    def test_random(self):
        self.raw[:] = np.random.default_rng(1190).uniform(0,7,self.raw.shape)
        for b in [0,1]:
            self.check(b)

    def test_one_failed_style(self):
        self.raw[506:,32:,0] = .25
        rows = self.check(0)
        rule = summarize(rows)['Rouse + Prefix']
        self.assertTrue(rule['work'])
        self.assertFalse(rule['passed'])

    def test_false_cost(self):
        rows = self.check(0)
        summary = summarize(rows)
        rows[4,5]['forecasts'] = 2
        with self.assertRaises(AssertionError):
            check_scores({'rules':summary},rows,sequential(self.raw,0,self.mask))

    def test_disclosures(self):
        rules = summarize(self.check(0))
        trial = dict(rules=rules,story_calls=253,play_calls=253,busy=0,threshold=2)
        data = dict(cases={f'{k:02}':trial for k in range(12)},
                    passes={n:12*int(rules[n]['passed']) for n in RULES})
        check_page(render(data),data)


if __name__ == '__main__':
    unittest.main()
