import unittest
import numpy as np
from subword_origin import controls,literal


class Tests(unittest.TestCase):
    def test_gate(self):controls()

    def test_presence(self):
        a=np.array([[1,1,2],[1,2,2],[3,4,4],[3,3,4]])
        b=literal(a,np.arange(4)[:,None])
        np.testing.assert_array_equal(b[0],b[1])
        np.testing.assert_array_equal(b[2],b[3])
        np.testing.assert_array_equal(b[0],-b[2])

if __name__=='__main__':unittest.main()
