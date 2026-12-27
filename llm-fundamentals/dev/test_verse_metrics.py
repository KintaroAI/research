"""F103. Fixtures for exact copying, changing writers and masked ratings."""
import random
import unittest

import verse_metrics as v


def mock():
    prompts = [str(i).zfill(127) + ' \n'[i % 2] for i in range(100)]
    item = dict(text=['a'*128]*100, routes=[[0]*128]*100, interval=0)
    arms = {name: item for panel in v.PANELS.values() for name in panel if name != 'real'}
    arms['another.size'] = item
    return dict(prompts=prompts, real=['b'*128]*100, arms=arms)


class TestMetrics(unittest.TestCase):
    def test_surface(self):
        self.assertEqual(v.lexemes("We know Hamlet's secre"), ['we', 'know', 'hamlet', 's'])
        texts = ['a'*48+'!'*80, 'a'*47+'?'*81]
        m = v.surface(texts, {'a'*47}, ['a'*48])
        self.assertEqual((m['words'], m['known'], m['copy_lengths']), (2, 1, [48, 47]))
        self.assertEqual(m['copy_rate'], .5)
        # Each has two constant grams and eleven distinct crossing the boundary.
        self.assertEqual(m['repeat_rate'], (117-13)/117)

    def test_copy_matches_exhaustive_scan(self):
        rng = random.Random(181)
        for _ in range(100):
            corpus, text = (''.join(rng.choices('AB ', k=k)) for k in (53, 18))
            expected = max(j-i for i in range(18) for j in range(i, 19) if text[i:j] in corpus)
            index = sorted(corpus[i:] for i in range(len(corpus)))
            self.assertEqual(v.longest_match(text, index), expected)

    def test_reevaluation_is_not_forced(self):
        routes = [[0]*128, [0]*16 + [1]*48 + [0]*64]
        for interval, opportunities in [(16, 14), (1, 254)]:
            m = v.switching(routes, interval)
            self.assertEqual(m['switch_rate'], 2/opportunities)
            self.assertEqual((m['early_switches'], m['late_switches']), (1, 1))
            self.assertEqual(m['switched_rate'], .5)
            self.assertEqual(m['runs'], [128, 16, 48, 64])
            self.assertEqual(m['mean_run'], 64)
        fixed = v.switching([[0]*128, [1]*128], 0)
        self.assertIsNone(fixed['switch_rate'])
        self.assertEqual(fixed['top_share'], .5)
        self.assertEqual(fixed['switches'], 0)
        with self.assertRaises(ValueError):
            v.switching(routes, 0)
        with self.assertRaises(ValueError):
            v.switching([[0] + [1]*127], 16)

    def test_masks_and_decoys(self):
        w = mock()
        v.validate(w)
        files, key = v.packets(w)
        self.assertEqual((files, key), v.packets(w))
        for panel, arms in v.PANELS.items():
            first = 0
            for shard, size in enumerate([34, 33, 33]):
                name = f'{panel}{shard}'
                trials = key[name]['trials']
                lines = files[name].splitlines()
                self.assertEqual(len(trials), len(lines))
                for arm in arms:
                    for col in (1, 2):
                        ids = sorted(t[col] for t in trials if t[0] == arm)
                        self.assertEqual(ids, list(range(first, first+size)))
                for (arm, i, j, side), line in zip(trials, lines):
                    self.assertNotEqual(i, j)
                    self.assertEqual(w['prompts'][i][-1], w['prompts'][j][-1])
                    _, left, right, ending = line.replace(r'\n', '\n').split('|')
                    self.assertEqual((left if side == 'A' else right), w['prompts'][i][-80:])
                    self.assertEqual(ending, ('b' if arm == 'real' else 'a')*128)
                first += size

    def test_scoring(self):
        w = mock()
        _, key = v.packets(w)
        grades = {name: ' '.join('1111'+side if arm == 'tree.1' else
                                  '0010'+('A' if side == 'B' else 'B')
                                  for arm, _, _, side in record['trials'])
                  for name, record in key.items()}
        report = v.summarize(w, key, grades)
        self.assertEqual(report['arms']['tree.1']['relevance'], 1.)
        self.assertEqual(report['arms']['tree.mix']['raw_relevance'], 1.)
        self.assertEqual(report['arms']['tree.mix']['relevance'], 0.)
        self.assertEqual(report['tree_one_minus']['pair.1']['meaning'], [1., 1., 1.])
        self.assertEqual(report['tree_one_overlaps']['tree.16']['meaning_disagreements'], 100)
        with self.assertRaises(ValueError):
            v.summarize(w, key, {**grades, 'part0': '0111A'})
        with self.assertRaises(ValueError):
            v.summarize(w, key, {**grades, 'part0': '0000C '*306})
        with self.assertRaises(ValueError):
            v.summarize(w, key, {name: r for name, r in grades.items() if name != 'extra0'})


if __name__ == '__main__':
    unittest.main()
