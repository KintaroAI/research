import unittest
import recursive_actions as rec


class Reuse(unittest.TestCase):
    def setUp(self):
        tile = ''.join(map(chr, range(65,101)))
        maps = {op: [tile.index(x) for x in rec.transform(tile, op, ())] for op in 'AB'}
        self.expansions = dict(u='AAB', v='AB', w='AAA', q='BA')
        self.links = dict(maps, C=list(range(36,72)))
        for k, path in self.expansions.items():
            self.links[k] = rec.compile_links(maps, path)

    def test_flattening(self):
        self.assertEqual(rec.expand('gwC', self.expansions), 'gAAAC')
        self.assertEqual(rec.compile_links(self.links, 'uwq'),
                         rec.compile_links(self.links, 'AABAAABA'))

    def test_distinct_targets(self):
        for target in ('A', 'B', 'AA'):
            for width in (2, 3):
                path = rec.reference(self.links, target, width)
                self.assertEqual(len(path), width)
                self.assertEqual(rec.compile_links(self.links, path),
                                 rec.compile_links(self.links, target))

    def test_swap_after_first(self):
        tiles = ['2'+'0'*35, '02'+'0'*34]
        for winner in ('v', 'uwq', 'BBAA'):
            rows = rec.test_group(self.links, tiles, winner)
            for ctx in rec.CONTEXTS:
                self.assertEqual(rows[ctx][0][2], rows[ctx][1][1])
                self.assertNotEqual(rows[ctx][0][1], rows[ctx][0][2])
