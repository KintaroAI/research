import unittest
import numpy as np

from .flat import key
from .quads import pack, SEP, Quads
from .pairs import Pairs


class Bank:
    def __init__(self, n):
        self.index = {key("passage: " + str(i)):[i,i+1] for i in range(n)}
        self.rows = np.eye(n, 768, dtype="f4")
        self.tokens = np.zeros((n,121), dtype="<u2")
        self.tokens[:,0] = 1
        self.tokens[:,1] = np.arange(n)+1000
        self.vectors = self.rows

    def get(self, name, query=False):
        return self.rows[[int(name)]]

    def lookup(self, ids):
        return int(ids[0])-1000


class QuadTest(unittest.TestCase):
    def test_contiguous(self):
        rows = np.zeros((4,121), dtype="<u2")
        rows[:,0] = 120
        for i in range(4):
            rows[i,1:] = np.arange(120)+112*i+500
        joined = pack(rows, range(4), [1]*4, [3,1,2,0])
        np.testing.assert_array_equal(joined, np.arange(456)+500)
        partial = pack(rows, range(4), [1]*4, [3,0])
        np.testing.assert_array_equal(partial, np.r_[rows[0,1:], SEP, rows[3,1:]])
        separate = pack(rows, [0,0,0,0], range(4), [0,1,2,3])
        self.assertEqual(len(separate), 483)
        self.assertEqual(sum(separate == SEP), 3)
        rows[1,1] += 1
        with self.assertRaises(ValueError):
            pack(rows, range(4), [1]*4, [0,1])

    def test_cutoff_tails_budget_and_full_opening(self):
        bank = Bank(90)
        for arm in ("Time","Group"):
            direct = Quads(bank, bank, arm)
            full = Quads(bank, bank, arm, 1000)
            pair = Pairs(bank, arm)
            for n in [0,1,2,3,4,5,15,17,31,62,63,64,65,66,70,83]:
                for system in [direct,full,pair]:
                    for i in range(len(system.records),n):
                        system.observe(str(i))
                    system.flush()
                np.testing.assert_array_equal(pair.order,direct.order)
                np.testing.assert_array_equal(pair.summaries,direct.summaries)
                for cue in ["0",str(max(n-1,0)),"89"]:
                    expected = pair.ask(cue,4)
                    got = direct.ask(cue,4)
                    self.assertEqual(full.ask(cue,4)["ranking"], expected["ranking"])
                    self.assertLessEqual(got["reads"], (n+3)//4+48)
                    if n <= 64:
                        self.assertEqual(got["ranking"], expected["ranking"])
                        self.assertEqual(got["reads"], expected["reads"]+(n+3)//4)

    def test_damaged_top_only(self):
        bank = Bank(80)
        s = Quads(bank, bank, "Time")
        for i in range(80):
            s.observe(str(i))
        s.flush()
        before = s.summaries.copy()
        self.assertEqual(s.ask("76",4)["ranking"][0],77)
        s.messages[:] = np.roll(s.messages,1,axis=0)
        self.assertNotIn(77,s.ask("76",4)["ranking"])
        np.testing.assert_array_equal(s.summaries,before)
        np.testing.assert_array_equal(s.keys,bank.rows)
