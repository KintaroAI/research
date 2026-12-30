"""F364. Test subset and ranking decisions."""
import unittest
import reencode_probe as probe
import shortcut_probe as prior


class TestKeys(unittest.TestCase):
    def test_metrics(self):probe.controls()
    def test_places(self):prior.controls()


if __name__=='__main__':unittest.main()
