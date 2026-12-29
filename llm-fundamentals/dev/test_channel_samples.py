from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import channel_samples as sampler


class Samples(unittest.TestCase):
    def test_paired_uniforms_and_boundaries(self):
        draws = sampler.uniforms()
        self.assertEqual(tuple(draws.shape), (4, 192))
        self.assertTrue(torch.equal(draws, sampler.uniforms()))
        self.assertEqual(len(set(tuple(r) for r in draws.tolist())), 4)
        self.assertTrue(((draws >= 0) & (draws < 1)).all())
        logits = torch.zeros(4, 256)
        u = torch.tensor([0., 1/256, .5, .99999], dtype=torch.float64)
        self.assertEqual(sampler.sample(logits, u).tolist(), [0, 1, 128, 255])
        # A 1.0 logit advantage gives 77.73% at temperature .8, 73.11% at 1.0.
        logits.fill_(-1e4)
        logits[:, 11] = 1.
        logits[:, 200] = 0.
        u = torch.tensor([0., .75, .76, .8], dtype=torch.float64)
        self.assertEqual(sampler.sample(logits, u).tolist(), [11, 11, 11, 200])

    def test_known_byte_sequence_and_raw_utf8(self):
        def increment(x):
            logits = torch.full((*x.shape, 256), -1e4)
            return logits.scatter_(-1, ((x+1) % 256).unsqueeze(-1), 0.)

        result = sampler.generate(increment, sampler.uniforms())
        self.assertEqual(result['replayed'], 4*192)
        self.assertEqual(result['max_error'], 0.)
        for row in result['rows']:
            first = ord(row['prompt'][-1])+1
            raw = bytes(i % 256 for i in range(first, first+192))
            self.assertEqual(bytes.fromhex(row['hex']), raw)
            self.assertEqual(row['sha256'], sha256(raw).hexdigest())
            self.assertEqual(row['continuation'], raw.decode(errors='replace'))

    def test_reject_future_leak(self):
        with self.assertRaisesRegex(AssertionError, 'future bytes'):
            sampler.generate(lambda x: x[:, -1:].unsqueeze(-1).expand(-1, x.size(1), 256),
                             sampler.uniforms())

    def test_loader_and_real_reader(self):
        with tempfile.TemporaryDirectory() as root, patch.object(sampler, 'LENGTH', 8):
            path = Path(root)/'Cycle-1461.pt'
            model = sampler.Reader('Cycle', 256)
            torch.save(model.state_dict(), path)
            record = dict(arm='Cycle', seed=1461, width=256, status='complete', step=20000,
                          setup='paired', checkpoint=sampler.digest(path))
            args = ('Cycle', 1461, 256, 'paired')
            for key in ('checkpoint', 'setup', 'arm', 'seed', 'width', 'status', 'step'):
                with self.assertRaises(AssertionError):
                    sampler.load_fit(path, dict(record, **{key: 'wrong'}), *args)
            self.assertIsNone(sampler.load_fit(path, dict(record, status='bigram'), *args))
            loaded = sampler.load_fit(path, record, *args)
            self.assertFalse(loaded.training)
            self.assertEqual(sampler.generate(loaded, sampler.uniforms())['replayed'], 4*8)


if __name__ == '__main__':
    unittest.main()
