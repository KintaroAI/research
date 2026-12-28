"""F140 data checks using synthetic sources and a small pinned F139 archive."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import chance_text as ct
import return_text as rt


class ChanceText(unittest.TestCase):
    def test_both_old_lanes_and_history(self):
        a = np.arange(129, dtype=np.uint8).reshape(1, 1, 129)
        b = a[:, :, ::-1]
        hashes = {k: rt.mt.digest(v.tobytes()) for k, v in dict(A=a, B=b).items()}
        manifest = json.dumps(dict(sha256=hashes)).encode()
        pin = rt.mt.digest(manifest)
        with TemporaryDirectory() as root, patch.multiple(rt, EPISODES=1, N=1):
            old = Path(root)
            (old/'data.json').write_bytes(manifest)
            np.savez(old/'data.npz', A=a, B=b)
            seen = {b'z'*48}
            rt.reserve_lanes(seen, old, pin)
            self.assertEqual(len(seen), 2*82+1)
            # Match just the last span from either old lane at a new offset.
            for row in (a, b):
                with self.assertRaises(ValueError):
                    rt.take([(1, row.tobytes()[-48:] + b'w'*81)], seen, 1)
            self.assertIn(b'z'*48, seen)
            with self.assertRaises(AssertionError):
                rt.reserve_lanes(set(), old, 'wrong manifest')
            np.savez(old/'data.npz', A=a, B=a)
            with self.assertRaises(AssertionError):
                rt.reserve_lanes(set(), old, pin)

    def test_shard_order_and_fallback(self):
        self.assertEqual(list(ct.SHARDS), [17, 18])
        with TemporaryDirectory() as root:
            base = Path(root)
            pins = {}
            for shard, letter in zip(ct.SHARDS, 'ab'):
                record = dict(source='GPT-3.5', story=letter*129)
                blob = json.dumps([record]).encode()
                (base/f'data{shard}.json').write_bytes(blob)
                pins[shard] = rt.mt.digest(blob)
            with patch.dict(rt.mt.FILES, data03=(base/'data03.json', None)):
                sequence = rt.stories(np.random.default_rng(ct.SEEDS[0]), pins)
                rows, indices, rejected = rt.take(sequence, {b'a'*48}, 1)
                self.assertEqual((rows.tobytes(), indices.tolist(), rejected),
                                 (b'b'*129, [[18, 0, 0]], 1))

    def test_fresh_schedule(self):
        self.assertEqual(ct.SEEDS, (1402701, 1402702, 1402800))
        stories = np.zeros((96, 320, 129), np.uint8)
        plays = np.ones((96, 8, 129), np.uint8)
        data, flags = rt.paired(stories, plays, ct.SEEDS[2])
        for e in range(96):
            rng = np.random.Generator(np.random.PCG64(1402800+e))
            positions = [i + int(rng.integers(32)) for i in range(64, 320, 32)]
            mixed, plain = 'AB' if rng.integers(2) else 'BA'
            np.testing.assert_array_equal(np.flatnonzero(flags['changed'][e]), positions)
            self.assertEqual(flags['play_A'][e], mixed == 'A')
            self.assertFalse(data[plain][e].any())
            np.testing.assert_array_equal(data[mixed][e, positions], plays[e])
