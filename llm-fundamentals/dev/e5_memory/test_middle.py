"""F622 synthetic controls. No external weights or archives."""
from unittest import TestCase
import numpy as np

from .middle import check_layers
from .middle_gate import fixtures
from .middle_open import MiddleHistory, parity
from .test_quads import Bank
from .trial_open import History, replay
from .verify_route import means


class MiddleTest(TestCase):
    def test_damage(self):
        fixtures()
        a = means(np.eye(32,768,dtype=np.float32))
        wrong = [a[0].astype(np.float32),*a[1:]]
        with self.assertRaises(ValueError):
            check_layers(dict(A=a,H=a,P=wrong))

    def test_ties_and_prior_refs(self):
        def fake(x):
            y = means(x)
            return [y[0].astype(np.float32),*y[1:]]
        bank = Bank(265)
        bank.rows[:] = bank.rows[0].copy()
        for cls,models,key in ((MiddleHistory,dict(A=means,H=fake,P=means),"H"),
                               (History,dict(A=means,C=fake,H=fake,L=fake,M=fake),"C")):
            h = cls(bank,models)
            h.advance(list(map(str,range(265))),265,2)
            answers = {}
            for name in models:
                h.active = name
                answers[name] = h.ask("1",4)
            t = replay(h,"1",answers,[1],True)
            for name in models:
                self.assertEqual(answers[name]["ranking"],[1,2,3,4])
                self.assertEqual(t[name][f"best_{key}_visited"],t[name]["visited"])
            answers["A"]["reads"] += 1
            with self.assertRaises(ValueError):
                replay(h,"1",answers,[1])

    def test_parity(self):
        a = dict(ranking=[1],reads=9,trace=dict(top=[1]))
        row = dict(case="fixture",arms=dict(A=a,H=a))
        parity(row,row)
        changed = dict(row,arms=dict(A=dict(a,reads=10),H=a))
        with self.assertRaises(ValueError):
            parity(changed,row)
