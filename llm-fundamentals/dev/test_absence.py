"""F109. Synthetic steps on disposable copies only."""
import json
import os
from pathlib import Path
import unittest

import numpy as np
import torch

import absence_train as train
from absence_text import accept, checked
from learning_routes import eb, te


class TestAbsence(unittest.TestCase):
    def test_exclusion(self):
        seen = set()
        self.assertTrue(accept(b'x'+b'y'*48,seen))
        self.assertFalse(accept(b'y'*48+b'z',seen))
        self.assertTrue(accept(b'y'*47+b'z',seen))

    def test_checkpoints(self):
        self.assertEqual(train.ENDS[-1],65_536)
        self.assertTrue(set(train.POINTS)<=set(train.ENDS))
        self.assertTrue(all(t%train.BLOCK==0 for t in train.ENDS))

    def test_exact_restart(self):
        te.configure()
        base=Path(os.environ['BASE'])
        initial=torch.load(checked(base,'SG/Table.pt'),map_location='cpu',weights_only=True)
        stamp=json.loads(checked(base,'SG/summary.json').read_bytes())['arms']['Table']['checkpoints']['4096']
        copies=train.restore_pair(initial,stamp)
        row=torch.arange(129,device='cuda')%26+97
        prefix=row[:33].cpu().numpy()
        bi,tri=np.zeros((27,27,2)),np.zeros((27,27,27,2))
        bi[:,:,0]=1.
        selector=((bi,tri),0.)
        k,raw,_=train.tick(copies['Table'],'Table',selector,row,prefix)
        self.assertTrue(np.isinf(raw[:2]).all() and k>=2)
        self.assertEqual(eb.fingerprints(copies['Free']),stamp)
        first=eb.fingerprints(copies['Table'])
        for key in stamp:
            self.assertEqual([i for i in range(4) if first[key][i]!=stamp[key][i]],[k])
        other=eb.returns.restore(eb.fork.model_state(*copies['Table']),eb.SEED)
        for models in [copies['Table'],other]:
            train.tick(models,'Table',selector,row,prefix)
        self.assertEqual(eb.fingerprints(copies['Table']),eb.fingerprints(other))
