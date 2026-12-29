import unittest

import numpy as np
import attention_replay as replay
import attention_sharing as study


class SharedAddresses(unittest.TestCase):
    def test_requires_anchor(self):
        z = np.zeros((1100, 3, 8))
        with self.assertRaises(ValueError):
            replay.evaluate(z, [1030], {'bad': study.Shared(32)})
        with self.assertRaises(ValueError):
            study.Shared(3)

    def test_against_direct_prefix_search(self):
        z = np.random.default_rng(179).normal(size=(1408, 3, 8))
        pos = np.arange(1152,1408)
        m = study.Shared(32)
        for t, row, _ in replay.rows(z, pos, {'share':m}):
            past = replay.Prefix(len(z),8)
            past.extend(z[:t+1,1:])
            view = replay.Memory(past)
            cells = replay.descent(z[t//32*32,0], view, 4)
            answer = replay.attend(z[t,0],view,cells,4)
            np.testing.assert_allclose(answer[0],row['share']['output'],atol=1e-13)
        self.assertEqual(m.calls, 8)

    def test_criteria(self):
        base = dict(rrmse=.2, tv=.15, probes=40)
        recent = dict(rrmse=.21, tv=.2, probes=0)
        data = dict(Tree=base, Recent=recent, Share8=dict(rrmse=.204,tv=.151,probes=5))
        self.assertTrue(study.passes(data,'',8))
        data['Share8']['rrmse'] = .207
        self.assertFalse(study.passes(data,'',8))


if __name__ == '__main__':
    unittest.main()
