"""CPU-only tests of online F232 page allocation and attention."""
import unittest

import torch

import audit232
import forest_attention as tree
from forest_cache import Pages, Stream, occupied
from story_normalized import Reader


class TestStream(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(232)

    def test_merge_order(self):
        pages = Pages(0)
        pages.append()  # The current page is always outside the retired set.
        count = 0
        for n in range(1,16385):
            _, merge = pages.append()
            count += int(merge is not None)
            self.assertEqual(count,n-n.bit_length())
            expected = {((k+1)<<level):1<<level for level,k in tree.cover(n,'Recent')}
            expected[n+1] = 1
            self.assertEqual({j:w for j,(_,w) in pages.live.items()},expected)
            self.assertEqual(len(pages.live),occupied(n,0))

    def test_every_page(self):
        self.assertEqual(list(audit232.layout('cpu')),[0]*256)

    @torch.inference_mode()
    def test_native(self):
        # Multiple levels of carry in the short and wider exact windows.
        model = Reader('Dense').double().eval()
        tokens = torch.randint(256,(1280,))
        for arm in ('Dense','Recent'):
            tree.install(model, arm)
            expected = model(tokens[None])[0]
            stream = Stream(model, arm, len(tokens))
            stream.reset(tokens)
            actual = stream.stream(save=True)
            torch.testing.assert_close(actual,expected,rtol=0,atol=1.e-9)
            if arm=='Recent':
                stream.reset(tokens)
                broken = stream.stream(save=True, weighted=False)
                self.assertGreater((actual-broken).abs().max().item(),.001)
                self.assertTrue(torch.equal(actual[:512], broken[:512]))

    def test_reject(self):
        m = Reader('Dense')
        for arm,t in [('Dense',129),('Recent',0),('Old',128)]:
            with self.assertRaises(ValueError):
                Stream(m,arm,t)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
