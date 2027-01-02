import unittest

import numpy as np
import torch
from torch.nn import functional as F

from .repair_gate import objective_checks
from .repair_learn import TEMP, layouts, mixed_loss, objective


class RepairTests(unittest.TestCase):
    def test_fixtures(self):
        self.assertEqual(objective_checks()["labels"],1024)

    def test_mixed(self):
        # Reconstruct random mixtures from the leaf-to-position mapping
        # in natural order. Require the same annotated and soft losses.
        rng = torch.Generator().manual_seed(621)
        x,q,z,w = [F.normalize(torch.randn((n,16),generator=rng,dtype=torch.float64))
                   for n in (1024,24,512,256)]
        pos=torch.arange(0,1024,43)
        raw=q@x.T
        for ids,owners in zip(*layouts(3,6210)):
            starts = np.r_[0,np.flatnonzero(np.diff(owners))+1,1024]
            size = np.diff(starts)
            self.assertEqual([sum(size==n) for n in (1,2,4)],[340,170,86])
            values,targets=[],[]
            for a,b in zip(starts[:-1],starts[1:]):
                v={1:x,2:z,4:w}[b-a][a//(b-a)]
                values.append(q@v)
                targets.append(raw[:,a:b].max(1).values)
            logp = F.log_softmax(torch.stack(values,1)/TEMP,dim=1)
            soft = F.softmax(torch.stack(targets,1)/TEMP,dim=1)
            labels = torch.tensor(np.searchsorted(starts[1:],pos.numpy(),side="right"))
            expected = (F.nll_loss(logp,labels)-(soft*logp).sum(1).mean())/2
            got=mixed_loss([z,w],q,raw,pos,torch.tensor(ids),torch.tensor(owners))
            torch.testing.assert_close(got,expected)

    def test_variants(self):
        x=torch.ones((1024,8))
        q=x[:1]
        pos=torch.zeros(1,dtype=torch.long)
        layers = [x[::2],x[::4]]
        mix=tuple(torch.from_numpy(t[0]) for t in layouts(1,1))
        for a in ("L","M"):
            main,aux,total=objective(a,x,layers,q,pos,mix)
            if a=="L":
                self.assertEqual(float(aux),0.)
                self.assertEqual(main.mean(),total)
            else:
                self.assertAlmostEqual(float(aux),np.log(596),places=5)
                self.assertEqual((main.mean()+aux)/2,total)
