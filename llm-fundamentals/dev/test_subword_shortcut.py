"""F361. Test the readout and its decisions."""
import unittest
import shortcut_probe as probe


class TestShortcut(unittest.TestCase):
    def test_decisions(self):probe.controls()
    def test_schedule(self):probe.schedule(396669301)


if __name__=='__main__':unittest.main()
