import unittest

import numpy as np

from .octets import Octets, children
from .parents import Recursive
from .test_quads import Bank


class OctetTest(unittest.TestCase):
    def test_partial_groups_ties_and_visibility(self):
        bank = Bank(330)
        # Exercise all eight remainders around the cutoff. Identical vectors at
        # separate addresses ensure that the original tie rule matters.
        bank.rows[::5] = bank.rows[0]
        before, now = Recursive(bank,"Group"), Octets(bank)
        for n in [0,1,2,3,4,5,7,8,9,17,63,65,*range(248,266),321]:
            for tree in (before,now):
                for j in range(len(tree.records),n):
                    tree.observe(str(j))
                tree.flush()
            for field in ("keys","order","owners","summaries","messages","minimum"):
                np.testing.assert_array_equal(getattr(now,field),getattr(before,field))
            for i, parent in enumerate(now.octets):
                block = now.messages[2*i:2*i+2].astype(np.float64)
                total = block.sum(0)
                expected = total/np.linalg.norm(total) if len(block)==2 else block[0]
                np.testing.assert_array_equal(parent,expected.astype(np.float32))
                self.assertEqual(now.earliest[i],min(now.order[8*i:8*i+8]))
            for q in ("0","329",str(max(0,n-1))):
                want = before.ask(q,4)
                want["reads"] += (n+7)//8
                now.width8 = 1000
                self.assertEqual(now.ask(q,4),want)
                now.width8 = 32
                answer = now.ask(q,4)
                self.assertLessEqual(answer["reads"],(n+7)//8+112)
                self.assertTrue(all(1<=p<=n for p in answer["ranking"]))
                if n<=256:
                    self.assertEqual(answer,want)
        np.testing.assert_array_equal(children(np.array([3,1]),7),[6,2,3])

    def test_plant_damage_recover(self):
        tree = Octets(Bank(264))
        for i in range(264):
            tree.observe(str(i))
        tree.flush()
        # The last original group loses a zero-score tie on the 32nd slot.
        target = int(tree.order[8*tree.earliest.argmax()])
        cue = str(target)
        self.assertEqual(tree.ask(cue,4)["ranking"][0],target+1)
        original = tree.messages.copy()
        tree.octets[:] = np.roll(tree.octets,1,axis=0)
        self.assertNotIn(target+1,tree.ask(cue,4)["ranking"])
        np.testing.assert_array_equal(tree.messages,original)
        tree.width8 = 33
        self.assertEqual(tree.ask(cue,4)["ranking"][0],target+1)

    def test_identical_repeated_text(self):
        tree = Octets(Bank(2))
        for _ in range(273):
            tree.observe("0")
        tree.flush()
        self.assertEqual(tree.ask("0",4),dict(ranking=[1,2,3,4],reads=35+64+32+16,candidates=16))
