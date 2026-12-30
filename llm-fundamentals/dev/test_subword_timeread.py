"""F421. Synthetic controls for temporal lookup and paired scoring."""
import unittest

import numpy as np

import backtrack_probe as walk
import freshnames_probe as panel
import timeread_probe as probe
import twotrees_index as tree
from test_subword_twotrees import Controls as IndexControls

eq = np.testing.assert_array_equal


class ReadControls(unittest.TestCase):
    def test_positions(self):
        for n in (384, 192):
            for method in tree.ARMS:
                s = probe.costs(method)
                self.assertEqual(s['logical'], 160 + 288 + 2 * (95+127+159) + 63+95)
                self.assertEqual(s['store'], (18021376 if method in ('Dual', 'Shuffle') else 13729280)
                                 + 24576*4 + 2*64*2)
                self.assertEqual(n * s['logical'], 1368*n)

    def test_edit(self):
        # Flip just one input in one version of each pair
        # and ensure the control only retains edits to the anchor itself.
        x = np.zeros((3, 2, 288), dtype='u2')
        x[np.arange(3), 1, [5, 77, 163]] = 7
        anchors = np.array([2, 5, 8])
        home = np.arange(9).reshape(3, 3)
        bank = np.zeros((18, 64), dtype='u2')
        bank[:9] = x[:, 1, :192].reshape(-1, 64)
        path = walk.paths(anchors, np.arange(9, 18).reshape(3, 3))
        eq(panel.intervention(bank, path['Walk'], x, home), x)
        no = panel.intervention(bank, path['Unrelated'], x, home)
        eq((no[:, 0] != no[:, 1]).sum(1), [0, 0, 1])
        values = np.tile(np.eye(2), (3, 1, 1))
        values[1, 1] = 0
        values[2, 0] = -values[2, 0]
        eq(probe.previous.win(values), [True, False, False])

    def test_borders(self):
        def item(x, y=.001):
            return dict(mean=x, ci=[y, .2])
        yes = item(.03)
        lead = item(.001)
        decide = probe.classify
        self.assertEqual(decide(yes, .95, lead), 'success')
        self.assertEqual(decide(yes, .94999, lead), 'negative')
        self.assertEqual(decide(yes, .95, item(0)), 'negative')
        self.assertEqual(decide(yes, .95, item(.001, 0)), 'inconclusive')
        self.assertEqual(decide(item(.029, .002), .95, lead), 'negative')
        self.assertEqual(decide(item(.0499), 1), 'negative')
        self.assertEqual(decide(item(.05), .95), 'success')
        self.assertEqual(decide(item(.05, 0), .95), 'inconclusive')

    def test_chronology(self):
        rng = np.random.default_rng(4212)
        address = rng.permutation(tree.SIZE)
        keys = rng.normal(size=(tree.SIZE, 128)).astype('f2')
        query = keys[:16]
        original = tree.build(keys, 'Time', 0)
        order = probe.chronological(keys[address], address)
        eq(original[0], address[order[0]])
        eq(original[1], order[1])
        a = tree.search(keys, {'Time': original}, query, 'Time')
        b = tree.search(keys[address], {'Time': order}, query, 'Time')
        eq(a[0], b[0])
        eq(a[1], address[b[1]])
        eq(a[2], address[b[2]])


if __name__ == '__main__':
    unittest.main()
