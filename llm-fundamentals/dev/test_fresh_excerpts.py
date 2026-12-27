import unittest
import numpy as np
import fresh_excerpts as ex


class Excerpts(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(ex.visits('SG'),('S'*64+'G'*64)*16)
        self.assertEqual(ex.visits('GS'),('G'*64+'S'*64)*16)
        self.assertEqual(np.bincount(ex.even_tape()).tolist(),[1024,1024])

    def test_repeat(self):
        b=bytes(range(128))
        ex.verify('id',b,{'other':bytes(range(1,129))})
        with self.assertRaises(ValueError):
            ex.verify('id',b+b,{})
        with self.assertRaises(ValueError):
            ex.verify('id',b,{'other':b'x'+b+b'y'})
