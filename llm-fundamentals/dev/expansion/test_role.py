"""F678. CPU checks with artificial logits. Only the open development panels."""
import os
from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn

from event_memory import panel
from expansion.role import Probe, make


class ProbeTest(unittest.TestCase):
    def test_readout(self):
        # Both orderings of two directed transfers. Object and names vary.
        scores = torch.full((4, 74), -20.)
        for i, (a,b,item,parity) in enumerate([(2,9,4,0),(9,2,4,1),(18,10,6,0),(10,18,6,1)]):
            scores[i, [a,32+b,64+item,72+parity]] = 20
        truths = torch.tensor([[2,4,9],[2,4,9],[18,6,10],[18,6,10]])
        template = torch.tensor([0,1,2,3])
        probe = Probe()
        self.assertEqual(probe(torch.zeros(4, 2, 256)).shape, (4,74))
        probe.net = nn.Identity()
        self.assertTrue(torch.equal(probe.predict(scores), truths))
        self.assertLess(probe.loss(scores, truths, template).item(), 1e-5)
        self.assertGreater(probe.loss(scores, truths, template^1).item(), 1.)

    def test_open_panels(self):
        tok = Path(os.environ.get('F257', '~/data/research/llm-fundamentals/exp_00257/001_corpus')).expanduser()
        if not (tok/'tokenizer.json').exists():
            self.skipTest('Set F257 to the open corpus directory')
        seen = set()
        for split,n,pairs in [('train',20480,320),('study',12288,96)]:
            rows = make(tok, split)
            self.assertEqual(rows['x'].shape, (n, 16))
            fam = set(map(tuple, rows['pair']))
            self.assertEqual(len(fam),pairs)
            self.assertFalse(seen & fam)
            seen.update(fam)
            with self.subTest(split=split):
                idx = np.arange(n)
                self.assertTrue(np.array_equal(rows['pair'][idx,rows['flip']],rows['y'][:,0]))
                self.assertTrue((panel.parse(rows['x'][:,:8],tok)<0).all())
                self.assertTrue((panel.parse(rows['x'][:,8:],tok)<0).all())
                vocab = panel.vocab(tok)
                ids = np.array([vocab[name] for name in panel.NAMES])
                actors = rows['x'][:,4:12]
                first = actors[idx, (rows['template'] != 7).astype(int)]
                self.assertTrue(np.array_equal(first,ids[rows['y'][idx,2*(rows['template']%2)]]))


if __name__ == '__main__':
    unittest.main()
