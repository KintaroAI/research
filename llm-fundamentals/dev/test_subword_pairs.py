"""CPU tests for F258, independent of the large source shards or any checkpoint."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from audit228 import recount
import subword_pairs as pairs


class CountingReader(torch.nn.Module):
    """A causal reader with analytically known logits and optional look-ahead."""

    def __init__(self, leak=False):
        super().__init__()
        self.leak = leak
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, ids, select):
        b, q = select
        assert not torch.is_grad_enabled() and ids.device.type == 'cpu'
        assert ids.shape[1] == pairs.T
        z = torch.zeros(len(b), pairs.V)
        z[:,42] = ids.cumsum(1)[b, q+int(self.leak)]/10.
        return z


class TestPairs(unittest.TestCase):
    def test_spelling(self):
        cases = pairs._synthetic()
        scores = pairs.evaluate(CountingReader(), cases)
        replay = pairs.evaluate(CountingReader(), cases, replay=True)
        np.testing.assert_allclose(scores, replay, rtol=0, atol=1e-10)
        # Compute each next-token probability directly, including both the shared
        # first ID and the final ID in the longer spelling.
        for j, prefix in enumerate(([2, 3, 6], [2, 4, 5, 6])):
            for k, answer in enumerate(([42, 43], [42, 44, 45])):
                total = 0
                for t, token in enumerate(answer):
                    z = np.float32(sum(prefix+answer[:t])/10.)
                    mass = np.exp(float(z))
                    total += np.log2((mass if token == 42 else 1)/(pairs.V-1+mass))
                self.assertAlmostEqual(scores[0,j,k], total, places=9)
        self.assertEqual(pairs._oracle(cases), 0)
        r, x = cases[0][0], cases[1][0]
        self.assertTrue(pairs._aligned(r, x))
        for i in (0, 1, 2, 3, 6):  # prefix, cue, gap, shared first ID, padding
            changed = x.copy()
            changed[0,1,i] += 1
            self.assertFalse(pairs._aligned(r, changed))

    def test_controls(self):
        row, ids = pairs._synthetic()
        rows = [dict(row[0], doc=i, template=i) for i in range(528)]
        pilots = rows[:16], np.repeat(ids, 16, axis=0)
        cases = rows[16:], np.repeat(ids, 512, axis=0)
        metrics = pairs.checks(CountingReader(), pilots, cases)
        for name in ('names', 'oracle', 'same', 'future'):
            self.assertEqual(metrics[name], 0)
        self.assertGreater(metrics['visible'], .001)
        self.assertLess(metrics['reduce'], 1e-10)
        self.assertGreater(pairs.checks(CountingReader(True), pilots, cases)['future'], .001)

    def test_ties(self):
        base = pairs._synthetic()[0][0]
        rows = [dict(base, group='transfer', gap=x) for x in (800, 1023, 1024, 1200)]
        scores = np.array([[[3, 1], [2, 5]], [[3, 2], [1, 1]],
                           [[1, 2], [3, 1]], [[2, 2], [4, 5]]], dtype=float)
        summary = pairs.summary(rows, scores)['transfer']
        recount(scores, summary)
        self.assertEqual((summary['both'], summary['reversed']), (1, 1))
        self.assertEqual(summary['short']['both'], 1)
        self.assertEqual(summary['long']['reversed'], 1)
        self.assertEqual(summary['equal_cue'], dict(n=0))

    def test_byte_boundaries(self):
        class ByteTokenizer:
            @staticmethod
            def encode(text, add_special_tokens):
                assert not add_special_tokens
                return SimpleNamespace(ids=list(text.encode()))
        # Force a crop inside a UTF-8 character. The common suffix must start
        # on its next valid boundary. Both words include a preceding space.
        pre = 'ä'.encode()+b'p'*1010+b'\n\n'
        pair = ['Ali', 'Amy']
        raw = np.zeros((2, 2, 8192), dtype=np.uint8)
        for j, cue in enumerate(pair):
            for k, answer in enumerate(pair):
                data = pre+b' '+cue.encode()+b' do '+answer.encode()
                raw[j,k,:len(data)] = np.frombuffer(data, dtype='u1')
        r = dict(first=len(pre)+1, target=len(pre)+8, start=len(pre), pair=pair)
        pieces = [bytes([i]) for i in range(256)]
        meta, x = pairs._encode(r, raw, ByteTokenizer(), pieces)
        self.assertEqual(meta['crop_bytes'], 2)
        self.assertTrue(pairs._aligned(meta, x))
        self.assertEqual(meta['token_gap'], 3)
        self.assertEqual(bytes(x[0,0,meta['lo'][0][0]:meta['end'][0][0]].tolist()), b' Ali')
        raw[1,1,r['target']+1] += 1
        with self.assertRaises(AssertionError):
            pairs._encode(r, raw, ByteTokenizer(), pieces)

    def test_hash(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'blob'
            path.write_bytes(b'changed')
            with self.assertRaises(AssertionError):
                pairs._read(path, 'f'*64)


if __name__ == '__main__':
    unittest.main()
