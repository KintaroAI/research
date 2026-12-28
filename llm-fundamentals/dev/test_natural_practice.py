"""F122. Check screening, controls and claims without training on any real passage."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np

from natural_practice import select, diagnostic, ARMS
from natural_score import gates, SOURCES, LIVE


def score(h, s):
    val = dict(story={'pair':h}, play={'pair':s})
    return val


def fixture():
    one = dict(probes={'0':score(1.,3.), '8192':score(1.,2.7), '12288':score(1.,2.7)},
               online={k:{'pair':2.} for k in LIVE})
    result = {k:deepcopy(one) for k in ARMS}
    for k in ('Single', 'Lag'):
        result[k]['probes']['12288']['play']['pair'] = 2.9
    return result


class Assign(unittest.TestCase):
    def test_screen(self):
        block = b'b'*48
        pool = [(1,b'a'*81+block), (2,b'a'*82+b'b'*47), (3,b'a'*129), (4,b'c'*129)]
        x, pos, dropped = select(pool, {block}, 2)
        self.assertEqual(pos, [2,4])
        self.assertEqual(dropped, [1,3])
        self.assertEqual(x.tobytes(), pool[1][1]+pool[-1][1])
        with self.assertRaises(ValueError):
            select(pool, {block}, 3)

    def test_no_labels(self):
        for key in ('Hard', 'Winner', 'Single'):
            self.assertIsNone(diagnostic(key, None, None))

    def test_labels_and_lag(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'SG'/'Hard').mkdir(parents=True)
            np.save(folder/'SG'/'Hard'/'choices.npy', np.array([1,0,1], np.uint8))
            np.savez(folder/'data.npz', shakespeare=np.array([1,1,0], bool))
            self.assertEqual(diagnostic('Lag', folder, 'SG').tolist(), [0,1,0])
            self.assertEqual(diagnostic('Source', folder, 'SG').tolist(), [1,1,0])

    def test_credit(self):
        for result in gates(fixture()).values():
            self.assertTrue(result['split'] and result['targeting'] and result['source'])
            self.assertFalse(result['prefer'])

    def test_missed_phase(self):
        for name in LIVE:
            case = fixture()
            case['Winner']['online'][name]['pair'] += .04
            self.assertFalse(gates(case)['Winner']['split'])
            self.assertFalse(gates(case)['Winner']['source'])

    def test_missed_probe(self):
        for name in SOURCES:
            case = fixture()
            case['Hard']['probes']['12288'][name]['pair'] += .04
            hard = gates(case)['Hard']
            self.assertFalse(hard['split'] or hard['targeting'] or hard['source'])

    def test_extra_cost(self):
        case = fixture()
        case['Hard']['online']['play']['pair'] -= .04
        self.assertTrue(gates(case)['Hard']['prefer'])
        case['Hard']['online']['return']['pair'] += .06
        self.assertFalse(gates(case)['Hard']['prefer'])
