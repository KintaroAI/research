"""CPU fixtures for F170. All bytes are synthetic."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import channel_transfer_inputs as task


def story(index, which, distance):
    before = 'Hi, '.encode()
    between = b' ' + b'x'*(distance-2) + b' '
    template = sha256(('Hi, \0 '+('x'*(distance-2))).encode().lower()).hexdigest()
    item = dict(source=index, original=which, pair=list(task.FAMILIAR), first=len(before),
                target=len(before)+4+distance, gap=distance,
                group=int(distance >= 128)+int(distance >= 256), template=template)
    ids = np.zeros((2, 2, 512), 'u1')
    for j, left in enumerate(task.FAMILIAR):
        for k, right in enumerate(task.FAMILIAR):
            seq = before+left.encode()+between+right.encode()
            ids[j, k, :len(seq)] = np.frombuffer(seq, dtype='u1')
    return item, ids


class TransferInputs(unittest.TestCase):
    def test_exposure_edges(self):
        raw = np.full(3*512+1, ord('.'), dtype='u1')
        for p, word in [(0, b'BiKy'), (509, b'juMY'), (1022, b'kity'), (1533, b'GuPy')]:
            raw[p:p+4] = list(word)
        # kity crosses the row boundary. Neither row contains the whole word.
        with patch.object(task, 'N', 3):
            for independent in (False, True):
                rows = task.training_rows(raw, np.array([2, 0, 1]), independent)
                self.assertEqual(task.spellings(rows, independent), {'biky', 'jumy', 'gupy'})
                held = task.training_rows(raw, np.array([2]), independent)
                self.assertEqual(task.spellings(held, independent), {'gupy'})
                words = [b'XXmIxYuzYz', b'\xffabc'+ 'KiGy'.encode(), b'fu', b'my']
                self.assertEqual(task.spellings(words, independent), {'mixy', 'yuzy', 'kigy'})

    def test_pair_design(self):
        chosen, ids, balance = task.design({'lily', 'lucy'})
        self.assertEqual(len({a[0] for a, _ in chosen}), 16)
        self.assertEqual(len(ids), 225)
        self.assertEqual(sorted(np.bincount(ids)), [14]*15+[15])
        self.assertEqual([sum(x) for x in balance], [64, 89, 72])
        for group in balance:
            self.assertLessEqual(max(group)-min(group), 1)
        for a, b in chosen:
            self.assertEqual((a[0], a[1], b[1], a[3], b[3]), (b[0], 'i', 'u', 'y', 'y'))
            self.assertNotEqual(a[2], b[2])
        forbidden = {s.lower() for pair in chosen for s in pair}
        other, _, _ = task.design(forbidden)
        self.assertTrue(forbidden.isdisjoint(s.lower() for pair in other for s in pair))
        self.assertEqual((chosen, ids, balance), task.design({'lily', 'lucy'}))

    def test_zero_padding_and_interventions(self):
        rows, old = zip(story(1, 1, 8), story(3, 0, 500))
        original = [seq[row['original'], row['original']].tobytes() for row, seq in zip(rows, old)]
        source = np.zeros((4, 2, 2, 512), 'u1')
        source[[1, 3]] = np.stack(old)
        pairs = [['Qizy', 'Qupy'], ['Ziry', 'Zuky']]
        changed = []
        for independent in (False, True):
            records = deepcopy(rows)
            data = task.replace(records, source, original, pairs, [1, 0], independent)
            self.assertEqual(task.check_changes(records, source, data), 0)
            self.assertEqual(data[1, 0, 1, -4:].tobytes(), b'Qupy')
            changed.append(data)
        np.testing.assert_array_equal(*changed)
        for i in [0, 4, 16, 511]:
            bad = data.copy()
            bad[0, 1, 0, i] ^= 1
            self.assertGreater(task.check_changes(records, source, bad), 0)
        corrupted = bytearray(original[0])
        corrupted[0] ^= 1
        with self.assertRaises(AssertionError):
            task.reconstruct(rows[0], bytes(corrupted), pairs[0])

    def test_stream_hashes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(task, 'N', 7), \
             patch.object(task, 'DRAWS', 3):
            root = Path(tmp)
            raw = b'Riny'+b'.'*(7*512+1-4)
            (root/'train.bin').write_bytes(raw)
            meta = dict(train=dict(sha=sha256(raw).hexdigest(), nbytes=len(raw)))
            (root/'manifest.json').write_text(json.dumps(meta))
            draws = {str(s): sha256(torch.randperm(7, generator=torch.Generator().manual_seed(s))
                                     [:3].numpy()).hexdigest() for s in task.SEEDS}
            setup = dict(stream=dict(corpus=meta), draws=draws)
            (root/'setup.json').write_text(json.dumps(setup))
            fits = {f'{a}-{s}': dict(draws=draws[str(s)], seed=s, status='complete',
                                    step=20000, targets=3*512)
                    for s in task.SEEDS for a in ('Cycle', 'Fixed', 'Dense', 'Butterfly')}
            report = dict(setup=task.digest(root/'setup.json'), manifest=task.digest(root/'manifest.json'),
                          widths={w: dict(complete=True, fits=fits) for w in ('1024', '2048')})
            (root/'verified.json').write_text(json.dumps(report))
            self.assertEqual(task.exposure(root, root, False), task.exposure(root, root, True))
            (root/'train.bin').write_bytes(raw[:-1]+b'?')
            with self.assertRaises(AssertionError):
                task.exposure(root, root, False)
            (root/'train.bin').write_bytes(raw)
            fits['Cycle-1462']['draws'] = 'wrong'
            (root/'verified.json').write_text(json.dumps(report))
            with self.assertRaises(AssertionError):
                task.exposure(root, root, True)


if __name__ == '__main__':
    unittest.main()
