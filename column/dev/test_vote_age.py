"""Synthetic voting, age, geometry and decision checks for C62."""
from collections import Counter
from unittest import TestCase

from verify_discover_groups import MARKS, effect
from vote_age import choices, combine, decision, frozen, paired


class VoteAgeTests(TestCase):
    def block(self, ages):
        words = ['A', 'B', 'AB', 'AAA']
        return dict(winner='A', best=0,
                    slots=[[word, age, 0, 0, 0, 0, .5] for word, age in zip(words, ages, strict=True)])

    def test_threshold_and_matched_control(self):
        before = self.block([63, 32, 64, 64])
        r = choices(before)
        self.assertEqual((r['Ordinary'], r['Mature'], r['eligible']), ('A','AB',2))
        self.assertEqual(Counter(r['Mask']), Counter(A=3, B=2, AB=1))
        self.assertEqual(before, self.block([63, 32, 64, 64]))

    def test_single_old_slot_and_fallback(self):
        r = choices(self.block([16, 16, 16, 64]))
        self.assertEqual(r['Mature'], 'AAA')
        self.assertEqual(r['Mask'], ['A', 'B', 'AB', 'AAA'])
        for ages in ([63]*4, [64]*4):
            r = choices(self.block(ages))
            self.assertEqual((r['Ordinary'], r['Mature'], r['Mask']), ('A','A',['A']))
            self.assertEqual(r['eligible'], 4 if ages[0] == 64 else 0)

    def test_mask_averages_results(self):
        row = choices(self.block([32, 32, 64, 64]))
        scores = {w: dict(credit=int(w=='B')*384) for w in ('A','B','AB')}
        values = combine([(row, scores)])
        self.assertEqual([values[k]['credit'] for k in ('Ordinary','Mature','Mask')], [0,0,128])

    def test_first_win_delay_reversals_and_censoring(self):
        history = [dict(Ordinary=a, Mature=b) for a,b in zip('AAABAA','BBAABA',strict=True)]
        r = paired(history, 'A', [True]*6)
        self.assertEqual(r['first'], {'Ordinary':16, 'Mature':48})
        self.assertEqual((r['gains'], r['losses'], r['delayed']), (1,3,2))
        self.assertEqual(r['lost_vote'], dict(Ordinary=1, Mature=1))
        self.assertIsNone(paired(history[:2], 'A', [True,True])['first']['Mature'])
        self.assertEqual(paired(history, 'A', [False]*6)['lost_vote']['Ordinary'], 0)

    def test_equal_effect_is_not_literal_credit(self):
        skills = dict(A=effect('A'), B=effect('B'), C=range(36,72))
        tiles = ['0'*m+'2'+'0'*(35-m) for m in sorted(MARKS)]*8
        base = dict(skills=skills, buttons=list(range(36)), tiles=tiles)
        for target, word, aligned in [('AAB','BAA',1), ('BA','AAAB',0)]:
            scores = frozen(base, target, word, {})
            self.assertEqual((scores['effect'],scores['aligned'],scores['exact']), (1,aligned,0))
            self.assertEqual((scores['transfer'], scores['credit']), (384,0))

    def test_strict_gates(self):
        rows = dict(Ordinary=dict(credit=100,transfer=200),
                    Mature=dict(credit=101,transfer=200), Mask=dict(credit=101))
        self.assertFalse(decision(rows,rows))
        rows['Mask']['credit'] -= 1
        self.assertTrue(decision(rows,rows))
        less = dict(rows, Mature=dict(credit=99,transfer=200))
        self.assertFalse(decision(rows,less))
