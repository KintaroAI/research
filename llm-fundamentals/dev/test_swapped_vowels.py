import unittest
import numpy as np
import torch
import swapped_vowels as s


class Vowels(unittest.TestCase):
    def test_roundtrip(self):
        tape=torch.arange(256)
        self.assertTrue(torch.equal(s.swap(s.swap(tape)),tape))
        self.assertEqual((s.swap(tape)!=tape).nonzero().flatten().tolist(),[97,101])
        self.assertEqual(bytes(s.swap(torch.tensor(list(b'a little bear'))).tolist()),b'e littla baer')

    def test_rows(self):
        a=np.array([[0,1,2],[2,3,4]],dtype=np.uint8)
        self.assertEqual(s.reverse_blocks(a),bytes(range(5)))
        with self.assertRaises(AssertionError):
            s.reverse_blocks(a[::-1])

    def test_common(self):
        def arm(h,g,n):
            return dict(initial={'H':h,'old-G':g},at={str(k):dict(result=k) for k in range(n)})
        self.assertEqual(len(s.compare(arm(1,2,2),arm(3,2,1))),1)
        with self.assertRaises(AssertionError):
            s.compare(arm(1,3,1),arm(1,2,2))
