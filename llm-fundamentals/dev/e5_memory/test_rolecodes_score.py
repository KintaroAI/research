"""Synthetic CPU fixtures for F635. No archived events or reader required."""
from itertools import product
import json
import unittest

import numpy as np

from .rolecodes_score import collisions, compare


def panel(k, flip=False):
    names = [f"A{k//4:02d}", f"B{k//4:02d}"]
    for order, verb, role in product(range(2), repeat=3):
        src = order ^ flip
        x, y = names[src], names[1-src]
        action, prep = ("received", "from") if verb else ("gave", "to")
        event = f"{x} {action} the c{k%4} box {prep} {y}."
        owner = src ^ verb ^ role
        yield dict(event=event, gold=names[owner], suffix=("before", "after")[role],
                   address=dict(Text=k*4+src*2+verb), pred=dict(Raw=names[owner]),
                   top=dict(Raw=[[owner, 1-owner], [2., 1.]]))


def fixture():
    rows = []
    for i in range(128):
        k = i % 96
        case = list(panel(k, i >= 96))
        for r in case:
            r["pred"].update(Pass=r["gold"], Fail=r["gold"])
        if 80 <= k < 90:
            case[3]["pred"]["Raw"] = None
        if 32 <= k < 43 or 82 <= k < 90:
            case[3]["pred"]["Pass"] = None
        if k == 32:
            case[2]["pred"]["Pass"] = None
        if 32 <= k < 44:
            case[3]["pred"]["Fail"] = None
        rows.extend(case)
    return rows


class RoleCodes(unittest.TestCase):
    def test_collision_bound(self):
        rows = list(panel(0)) + list(panel(1)) + list(panel(0, True))
        ids = np.zeros(8, np.uint16)
        values = np.arange(32, dtype=np.int8).reshape(8, 4)[:, ::2]
        payload = dict(id=ids, values=values)
        self.assertEqual(collisions(rows, payload, "Raw")["panel_ceiling"], 3)
        values[2] = values[0]
        self.assertEqual(collisions(rows, payload), dict(
            distinct_codes=7, reversal_pairs=4, collisions=1, panel_ceiling=1, distinct_ceiling=1))
        with self.assertRaisesRegex(ValueError, "same prompt"):
            collisions(rows, payload, "Raw")
        values[3] = values[1]
        result = collisions(rows, payload)
        self.assertEqual((result["collisions"], result["panel_ceiling"]), (2, 1))
        with self.assertRaises(ValueError):
            collisions(rows[:-1], payload)

    def test_prediction_guards(self):
        rows = list(panel(0)) + list(panel(0, True))
        payload = dict(id=np.arange(4, dtype=np.uint16))
        rows[0]["top"]["Raw"][1][0] = 3.
        with self.assertRaisesRegex(ValueError, "same prompt"):
            collisions(rows, payload, "Raw")
        for i in (0, 12):
            rows[i]["top"]["Raw"][1] = [1., 1.]
        with self.assertRaisesRegex(ValueError, "tie"):
            collisions(rows, payload, "Raw")
        for i in (0, 12):
            rows[i]["pred"]["Raw"] = None
        self.assertEqual(collisions(rows, payload, "Raw")["reversal_pairs"], 2)

    def test_retention(self):
        result = compare(fixture(), ("Raw", "Pass", "Fail"))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["Raw"]["delta"]["ci95"], [0., 0.])
        expected = dict(rows=1004, role=[511, 493], verb=[512, 492], role_pairs=493,
                        reversal_pairs=492, panels=109, retained=107, lost=11, gained=2,
                        distinct_panels=96, distinct_complete=77, distinct_retained=75,
                        distinct_gained=2, distinct_lost=11, passed=True)
        score = result["Pass"]
        self.assertEqual({k: score[k] for k in expected}, expected)
        self.assertEqual(score["retention"]["point"], 107/118)
        self.assertEqual(score["delta"]["point"], -9/128)
        fail = result["Fail"]
        self.assertEqual((fail["retained"], fail["panels"], fail["passed"]), (106, 116, False))
        # Give every repeated panel exactly its cluster's bootstrap multiplicity.
        freq = np.random.default_rng(635).multinomial(24, [1/24]*24, size=20000)
        weights = freq[:, (np.arange(128) % 96)//4]
        total = weights.sum(1) - weights[:, 80:90].sum(1)
        keep = total - weights[:, 32:43].sum(1)
        bounds = np.percentile(keep/total, [2.5, 97.5])
        np.testing.assert_allclose(score["retention"]["ci95"], bounds)

    def test_drift(self):
        rows = fixture()
        rows[-1]["pred"]["Pass"] = None
        with self.assertRaisesRegex(ValueError, "repeated"):
            compare(rows, ["Pass"])
        rows[0]["pred"]["Raw"] = None
        with self.assertRaisesRegex(ValueError, "raw panels"):
            compare(rows, ["Raw"])
