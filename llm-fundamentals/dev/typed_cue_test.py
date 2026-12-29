"""CPU checks for typed fixtures, admission and interpretation."""
import unittest

import numpy as np
import torch

import rare_cue as r
import typed_cue as t
import typed_cue_verify as v


class TestTypedCue(unittest.TestCase):
    def test_draws(self):
        signatures, obs = t.fixtures()
        self.assertEqual(obs['pair mismatch', 'one versus typed'], (0,14592))
        self.assertEqual(obs['leaks', 'training and held'], (0,5760))
        v.data_check(dict(inputs=signatures))

    def test_discriminator(self):
        cases = t.cases('typed', t.HELD)
        np.testing.assert_array_equal((cases.x >= 97).sum(-1), np.ones_like(cases.y))
        np.testing.assert_array_equal((cases.x < 56).sum(-1), np.ones_like(cases.y))
        pred = cases.decoy[:, None].repeat(8, 1)
        groups = r.score(pred, cases)['groups']
        self.assertEqual(groups, v.count_answers(cases.x, pred, 'typed'))
        self.assertTrue(all(g['correct']==64 and g['copied']==448 for g in groups))
        self.assertFalse(v.passed(groups))
        cases.x[0, 0, -2] = 0
        with self.assertRaises(ValueError):
            t.paired_changes(t.cases('1', t.HELD), cases)

    def test_threshold(self):
        for correct, recovered, expected in ((461,404,True),(460,404,False),(461,403,False)):
            groups = [dict(correct=correct, recovered=recovered, count=512, conflicts=448)]*3
            self.assertEqual(r.acquired(groups), expected)
            self.assertEqual(v.passed(groups), expected)

    def test_gap(self):
        def counts(hits):
            return [dict(correct=hits)]*3
        scores = {(seed,task,arm):counts(512) for seed in t.STARTS
                  for task in ['1','128'] for arm in ['Exact','Cross']}
        scores[1471,'1','Cross'] = counts(64)
        first = v.decision(scores, ['1','128'])
        self.assertFalse(first['success'])
        self.assertFalse(first['attention_gaps'])
        scores[1472,'1','Cross'] = counts(460)
        both = v.decision(scores, ['1','128'])
        self.assertEqual(len(both['attention_gaps']),3)
        self.assertTrue(both['attention_gaps'][0]['repeated_pass'])

    def test_isolation(self):
        for arm in r.ARMS:
            self.assertEqual(r.work(arm), v.audit_work(arm))
        exact = r.reader('Exact', 1471)
        tree = r.reader('Cross', 1471)
        for a, b in zip(exact.parameters(), tree.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(exact.kind, 'dense')
        self.assertEqual(tree.kind, 'tree')
        with torch.no_grad():
            x = torch.tensor(t.cases('typed', t.HELD).x[0,:2], dtype=torch.long)
            for model in (exact, tree):
                out = model(x, last=True)
                torch.testing.assert_close(out, model(x)[:, -1])
                self.assertFalse(torch.equal(*out.unbind()))
            self.assertTrue(torch.equal(*tree(x, last=True, erase=True).unbind()))


if __name__ == '__main__':
    unittest.main()
