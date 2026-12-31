"""Small known events for the frozen F314 writer. No task data required."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from memory_eight import Eight, HASHES
from subword_open import receive


EVENTS = [
    'The red box holds the key. The blue box holds the coin.',
    'The red box holds the coin. The blue box holds the key.',
    'Alice has the blue box. Tom has the red box.',
    'The blue box is with Alice. The red box is with Tom.',
]


@unittest.skipUnless(torch.cuda.is_available(), 'archived F314 CUDA writer')
class MemoryEight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(os.environ.get('DATA', '~/data/research/llm-fundamentals'))
        cls.writer = Eight(data, 'cuda')

    def test_frozen_roundtrip(self):
        self.assertEqual(self.writer.hashes, HASHES)
        self.assertFalse(self.writer.model.training)
        self.assertFalse(any(p.requires_grad for p in self.writer.model.parameters()))
        messages, passed = self.writer.encode(EVENTS)
        self.assertEqual(passed, [True]*4)
        wire = messages.numpy().astype('<f2').view('u1').reshape(4, 1024)
        _, actual = receive(self.writer.model, wire, 16, 1)
        for text, record, flag in zip(EVENTS, actual, passed):
            source = self.writer.tokenizer.encode(text, add_special_tokens=False).ids
            self.assertEqual(flag, np.array_equal(record[:len(source)], source))
        self.assertEqual(messages.shape, (4, 2, 256))
        self.assertEqual(messages.device.type, 'cpu')
        self.assertEqual(messages.dtype, torch.float32)
        self.assertTrue(torch.equal(messages, messages.half().float()))
        self.assertFalse(torch.equal(messages[0], messages[1]))
        with patch('memory_eight.CHUNK', 3), patch('memory_eight.receive') as decoder:
            reverse, flags = self.writer.encode(EVENTS[::-1], check=False)
            decoder.assert_not_called()
        self.assertEqual(flags, [])
        self.assertTrue(torch.equal(messages, reverse.flip(0)))

    def test_padding_and_damaged_ids(self):
        rows, lengths = self.writer._rows(EVENTS)
        self.assertEqual(lengths.tolist(), [14, 14, 12, 14])
        self.assertEqual(rows[0].tolist(), [451, 766, 687, 4924, 262, 1613, 13, 296,
                                           1041, 687, 4924, 262, 2066, 13, 452, 283])
        rows[0, 5] = 2066  # a real key became a coin
        rows[1, 13] = 0    # genuine sentence-final period
        rows[2, 12] = 0    # first padding token
        with patch('memory_eight.receive', return_value=(None, rows)):
            _, flags = self.writer.encode(EVENTS)
        self.assertEqual(flags, [False, False, True, True])
        for invalid in ('', EVENTS[0] * 2):
            with self.assertRaises(ValueError):
                self.writer.encode([invalid])


if __name__ == '__main__':
    unittest.main()
