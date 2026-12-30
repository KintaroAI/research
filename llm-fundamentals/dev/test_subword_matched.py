"""CPU checks for the matched corpus."""
import unittest
import numpy as np
import subword_matched as m


class Tests(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(len(m.controls()),6)

    def test_joint(self):
        x,y = np.arange(112),np.arange(130,146)
        for index in range(32,97):
            banned = {x[index:index+16].astype('<u2').tobytes()}
            self.assertEqual(m.accept(x,y,banned,[set() for _ in range(3)]),'overlap')

    def test_under(self):
        with self.assertRaises(ValueError):
            m.draw([[]])

    def test_repeats(self):
        q = np.arange(4).repeat(16).reshape(4,16)
        p = np.repeat(q,4,axis=1)
        self.assertEqual(m.lexical(q,p)['estimate'],1)
        self.assertEqual(m.lexical(q,p[::-1])['estimate'],0)
        self.assertEqual(m.lexical(q*0,p*0)['estimate'],.25)


if __name__=='__main__':
    unittest.main()
