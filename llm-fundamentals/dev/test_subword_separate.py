"""F362. Check all three gradient paths and the combined decision."""
import unittest
import separate_heads as network
import separate_probe as tests


class TestPaths(unittest.TestCase):
    def test_paths(self):network.controls()
    def test_limits(self):tests.controls()


if __name__=='__main__':unittest.main()
