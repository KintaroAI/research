"""CPU controls for the separate branches."""
import unittest
import fork_heads as net
import fork_probe as gate
import align_objectives as loss

class TestFork(unittest.TestCase):
    def test_model(self):net.controls()
    def test_anchors(self):loss.controls()
    def test_decisions(self):gate.controls()

if __name__=='__main__':unittest.main()
