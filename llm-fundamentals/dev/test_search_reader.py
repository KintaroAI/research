"""F175 CPU fixtures for the full reader, causality and loss accounting."""
import unittest

import numpy as np
import torch

import search_reader as study
from story_normalized import Reader


class TestReader(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(175)

    def test_independent_targets(self):
        y = torch.randint(256, (512,))
        data = torch.randn(512, 256)
        self.assertLess(study.check_score(data, y), 2e-5)
        self.assertFalse(torch.equal(study.score(data, y), study.score(data, y.roll(1))))

    def test_prefix_and_short_context(self):
        model = Reader('Dense').eval().double()
        tokens = torch.randint(256, (768,))
        changed = tokens.clone()
        changed[577:] = 0
        with torch.no_grad():
            dense = study.forward(model, tokens[:384], 'Full')
            for policy in study.ARMS[1:]:
                a = study.forward(model, tokens, policy)
                b = study.forward(model, changed, policy)
                torch.testing.assert_close(a[:577], b[:577], rtol=0, atol=0)
                torch.testing.assert_close(a[:384], dense, rtol=1e-10, atol=1e-10)

    def test_chunk_boundaries(self):
        z = torch.randn(768, 2, 3, 64)
        for policy in study.ARMS[1:]:
            a = study.sparse(z, policy, chunk=347)
            b = study.sparse(z, policy, chunk=64)
            torch.testing.assert_close(a, b)

    def test_paired_direction_and_tolerance(self):
        def mock(loss):
            return dict(rows=[[loss, 0]]*16, bpb=loss)
        data = {a: mock(1.) for a in study.ARMS}
        data['Recent+'] = mock(1.01)
        self.assertTrue(study.result(data)['passed'])
        data['Full'] = mock(.94)
        self.assertFalse(study.result(data)['passed'])
        self.assertEqual(study.paired(np.ones(16))['wins'], 16)


if __name__ == '__main__':
    unittest.main()
