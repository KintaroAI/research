import unittest
import latent_pair as pair
from test_latent_edits import TestEdits


class TestReplacement(unittest.TestCase):
    def test_change(self):
        new=list(pair.edits.contrast(pair.FIRST))
        old=list(pair.edits.contrast())
        self.assertEqual(bytes(new[0][0]),b'new car.')
        for i in range(1,4):
            self.assertTrue((new[i]==old[i]).all())


if __name__=='__main__':
    unittest.main()
