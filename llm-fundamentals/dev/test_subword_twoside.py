"""F345. CPU tests of the loss, sign assignment and scoring."""
import unittest
import direction_probe as direction
import twoside_loss as objective
import twoside_probe as gate

class TestTwoSides(unittest.TestCase):
    def test_target(self):objective.controls()
    def test_order(self):direction.controls()
    def test_screen(self):gate.controls()

if __name__=='__main__':unittest.main()
