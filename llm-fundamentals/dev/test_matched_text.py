import collections
import json
import random
import unittest

import numpy as np

import matched_text as m


class TestMatchedText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.probes, cls.meta = m.corpora()

    def test_sources(self):
        self.assertEqual(m.normalize(" a-GIRL!  123\nOnce's "), b'a girl once s')
        self.assertEqual(self.meta, json.loads(json.dumps(self.meta)))
        self.assertEqual(self.meta['story_rows']['data00'], [5000, 10000])
        for name in 'SGH':
            post = self.meta['post'][name]
            for key, data, n in (('train', self.train, 786433), ('probe', self.probes, 65537)):
                self.assertEqual(len(data[name]), n)
                self.assertEqual(m.digest(data[name]), post[key])
                self.assertNotIn(b'  ', data[name])
                self.assertEqual(set(data[name]), set(b'abcdefghijklmnopqrstuvwxyz '))
            self.assertEqual(post['excluded_blocks'], [19, 20, 93, 94] if name == 'H' else [])
            self.assertEqual(post['excluded_bytes'], 512 if name == 'H' else 0)
        self.assertEqual(self.meta['post']['H']['probe'],
                         'd4ddcabcc254af5b4e29724ae1cddcbdaf97c943f58c758fe16fb7e4696ee85f')

    def test_all_windows_independently(self):
        # No anchor shortcut. Compare every 128-byte substring including all seams
        # in both the individual probes and each of the eight mixed streams.
        def windows(data):
            return (data[i:i+128] for i in range(len(data)-127))
        held = set()
        for text in self.probes.values():
            held.update(windows(text))
        for pair in ('SG', 'GH'):
            for scale in (64, 512):
                for first in (0, 1):
                    raw, _, _ = m.stream(pair, self.probes, scale, first)
                    held.update(windows(raw))
        for text in self.train.values():
            self.assertTrue(held.isdisjoint(windows(text)))

    def test_unaligned_match(self):
        raw = random.Random(1).randbytes(707)
        self.assertEqual(m.matches(raw[7:134], {'G': raw}), [])
        self.assertEqual(m.matches(b'xyz' + raw[7:135], {'G': raw}), [(3, 131, 'G', 7, 135)])
        self.assertEqual(m.matches(raw[63:191], {'G': raw}), [(0, 128, 'G', 63, 191)])
        self.assertEqual(m.matches(raw[-128:], {'G': raw}), [(0, 128, 'G', 579, 707)])

    def test_new_seam_is_checked(self):
        raw = random.Random(9).randbytes(1+128*6)
        train = {'G': raw[129:257], 'H': raw[65:129]+raw[257:321]}
        result, meta = m.clean_probe(raw, train, size=385)
        self.assertEqual([p['blocks'] for p in meta['exclusions']], [[1], [0, 2]])
        self.assertEqual(result, raw[:1] + raw[385:])

    def test_visit_intervals(self):
        for scale in (64, 512):
            visits = m.visits(scale)
            for role in (0, 1):
                spans = sorted((a, b) for k, a, b in visits if k == role)
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(spans[-1][1], 65536)
                for (a, b), (c, _) in zip(spans, spans[1:]):
                    self.assertEqual(b, c)
                    self.assertTrue(scale//2 <= b-a <= 3*scale//2)
                self.assertTrue(0 < spans[-1][1]-spans[-1][0] <= 3*scale//2)
            for a, b in zip(visits, visits[1:]):
                self.assertFalse(a[0] == b[0] and a[2] == b[1])

    def test_pairing(self):
        for scale in (64, 512):
            for pair in ('SG', 'GH'):
                raw, labels, splice = m.stream(pair, self.probes, scale, 0)
                reverse, flipped, other = m.stream(pair, self.probes, scale, 1)
                self.assertEqual((len(raw), len(labels), len(splice)), (131072,)*3)
                self.assertEqual(labels.dtype, np.uint8)
                self.assertEqual(splice.dtype, np.bool_)
                self.assertFalse(splice[0])
                self.assertEqual(labels[0], 0)
                self.assertEqual(labels.sum(), 65536)
                np.testing.assert_array_equal(flipped, 1-labels)
                np.testing.assert_array_equal(other, splice)
                change = np.r_[False, np.diff(labels) != 0]
                self.assertTrue(splice[change].all())
                self.assertTrue((splice & ~change).any())
                for side, name in enumerate(pair):
                    target = self.probes[name][1:]
                    counts = collections.Counter(target)
                    for text, seq in ((raw, labels), (reverse, flipped)):
                        observed = np.frombuffer(text, dtype=np.uint8)[seq == side].tobytes()
                        self.assertEqual(collections.Counter(observed), counts)
                    shuffled = m.permuted(name, self.probes[name])
                    def pieces(text):
                        return sorted(text[i:i+128] for i in range(0, len(text), 128))
                    self.assertEqual(pieces(shuffled), pieces(target))
                    self.assertNotEqual(shuffled, target)


if __name__ == '__main__':
    unittest.main()
