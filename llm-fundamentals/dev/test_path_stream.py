import unittest
from itertools import permutations

import torch

import audit247
from online_paths import Reader
import path_stream as driver


class TestStream(unittest.TestCase):
    def test_retained(self):
        torch.set_num_threads(1)
        raw = torch.randn(2048, 4, 3, 64)
        store = Reader(4, 16, raw, True)
        for j in range(16):
            store.begin(True)
            slot, width = store.pages.live[j+1]
            self.assertEqual(width, 1)
            store.kv[slot].copy_(raw[j*128:(j+1)*128, :, 1:])
            store.bias[slot].zero_()
            audit247.inspect(store, raw, j)
        self.assertTrue(store.retired)
        store.reset()
        self.assertFalse(store.retired)
        self.assertTrue(store.archive.isnan().all())

    def test_storage(self):
        for prior, n in ((None, 64), (1, 8), (4, 11)):
            reader = Reader(prior, 64, torch.empty(1))
            self.assertEqual(len(reader.kv), n)
            self.assertFalse(hasattr(reader, 'archive'))
        with self.assertRaises(AssertionError):
            Reader(1, 64, torch.empty(1), True)

    def test_order(self):
        data = [dict(order=list(order), seconds=dict(Dense=2., Recent=.8, Key4=1.))
                for order in permutations(driver.ARMS)]
        result = driver.summarize(data)
        audit247.verify_clock(data, result)
        self.assertEqual(result['Key4']['relative']['Dense'], 2.)
        data[0]['order'].reverse()
        with self.assertRaises(AssertionError):
            audit247.verify_clock(data, result)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA test')
    def test_actual_reader(self):
        facts = audit247.synthetic('cuda')
        self.assertEqual(len(facts['addresses']), 64)
        self.assertLess(max(facts['direct']), .001)
        self.assertGreater(min(facts['opening']), .001)


if __name__=='__main__':
    unittest.main()
