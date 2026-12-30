"""CPU-only F257 tests. All inputs are synthetic."""
from io import BytesIO
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import audit257 as audit
import subword_corpus as sub


class TestCorpus(unittest.TestCase):
    def test_blocks(self):
        for raw in (b'\n\na\n\nb', ('🖋'*40+'\n\nA 🎵 word').encode(), b'', b'a'*13):
            for size in range(4, 15):
                chunks = list(sub.blocks(BytesIO(raw), size))
                self.assertEqual(b''.join(chunks), raw)
                self.assertTrue(all(0 < len(x) <= size and x.decode() for x in chunks))
        self.assertEqual(list(sub.blocks(BytesIO(b'a\n\nb\n\nxyz'), 5)), [b'a\n\n', b'b\n\n', b'xyz'])

    def test_fallback(self):
        tok = sub.fit(['a'], 256)
        pieces = sub.byte_map(tok)
        for x in ('', ' a', '🦋', '한글', '\0', 'é', 'e\u0301'):
            ids = tok.encode(x).ids
            self.assertEqual([pieces[i][0] for i in ids], list(x.encode()))
        self.assertEqual(sub.controls(pieces), [1]*4)
        with self.assertRaises(ValueError):
            sub.check(b'b', [-1], pieces)

    def test_pipeline(self):
        rng = random.Random(257)
        sample = ''.join(rng.choices(' abcdefghijklmnopqrstuvwxyz', k=260000))
        with TemporaryDirectory() as folder:
            base = Path(folder)
            out = base/'packed'
            manifest = dict(code=sub.digest(sub.HERE/'story_corpus.py'))
            for name in sub.PARTS:
                path = base/(name+'.bin')
                raw = (sample if name == 'train' else name+'🦋 '*40000).encode()+b'\n\nend'
                path.write_bytes(raw)
                manifest[name] = dict(sha=sub.digest(path), nbytes=len(raw))
            sub.write(base/'manifest.json', manifest)
            with patch.object(sub, 'MANIFEST', sub.digest(base/'manifest.json')):
                for phase in ('preflight', 'run', 'verify'):
                    sub.main(phase, out, base)
                data = sub.load(out/'verified.json')
                self.assertEqual(data, sub.load(out/'scores.json'))
                self.assertEqual('negative', data['decision'])
                # A valid ID with the same byte length should still fail replay.
                target = out/'train.bin'
                pieces = sub.load(out/'pieces.json')
                ids = np.fromfile(target, dtype='<u2')
                index = next(i for i,k in enumerate(ids) if len(pieces[k]) == 2)
                ids[index] = (ids[index]+1)%256
                ids.tofile(target)
                with self.assertRaises(AssertionError):
                    audit.audit(out, data)
                ids[index] = 10001
                ids.tofile(target)
                with self.assertRaises(AssertionError):
                    audit.audit(out, data)
                ids.tofile(base/'train.bin')
                with self.assertRaises(AssertionError):
                    sub.bind(base)


if __name__ == '__main__':
    unittest.main()
