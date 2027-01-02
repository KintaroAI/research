import unittest

from .bridge_score import fixtures, qualify,BASE
from .bridge_path import grid
from .read_cases import queries


class TestBridge(unittest.TestCase):
    def test_fixture(self):
        self.assertEqual(fixtures(),3)

    def test_intervention(self):
        arms = {k:dict(final=128 if k!="Empty" else 64,n=128,panels=int(k!="Empty"),
                       verb=[64,64],role=[64,64],reversal_pairs=64) for k in BASE}
        self.assertFalse(qualify(arms)["exchange"])
        arms["TextOpposite"]["final"] = 96
        self.assertTrue(all(qualify(arms).values()))

    def test_no_visits_in_owner(self):
        owner = list(queries("pilot","owner"))
        rows = grid("pilot",owner)
        self.assertEqual(len(rows),512)
        for r in rows:
            self.assertNotIn("visited",owner[0]["suffix"])
            self.assertEqual(r["suffix"].count("visited"),2)
