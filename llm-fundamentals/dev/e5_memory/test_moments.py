"""Synthetic CPU checks for F637. No external training or evaluation files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from . import moments as m


class MomentTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(637)
        self.old = np.ones((65, 8))
        self.old[:, :7] = rng.normal(size=(65, 7))
        self.old[:, 2] += 2*self.old[:, 1]
        self.h = np.ones((47, 8))
        self.h[:, :7] = rng.normal(size=(47, 7))
        self.h[:, 4] = self.h[:, 3]   # singular Gram without damping
        self.c = m.moment(self.old)
        self.g = m.moment(self.h)
        self.y = rng.normal(size=(47, 11))
        self.w = rng.normal(size=(8, 11)).astype(np.float32).astype(np.float64)
        self.residual = self.y - self.h@self.w
        self.rhs = self.h.T@self.residual/len(self.h)

    def test_scalar_and_identity(self):
        self.assertEqual(m.fixtures()["scalar_error"], 0.)
        self.assertGreater(m.inspect(self.c)["offdiag_fraction"], 0.)
        evidence = m.identity(self.old,self.c)
        self.assertLess(evidence["identity_error"],1.e-11)
        self.assertGreater(evidence["damaged_error"],1.e-6)
        for defect in ("indefinite", "asymmetric", "bias", "alignment"):
            bad = self.c.copy()
            if defect == "indefinite":
                bad[0,0] = -1
            elif defect == "asymmetric":
                bad[0,2] += 1
            elif defect == "bias":
                bad[-1,-1] = .5
            else:
                bad = bad[::-1,::-1]
            with self.assertRaises(ValueError):
                (m.identity(self.old,bad) if defect=="alignment" else m.inspect(bad))

    def test_three_penalties_against_augmented_least_squares(self):
        n = len(self.h)
        for method in m.METHODS:
            a,p,lam = m.system(self.g,self.c,method)
            self.assertAlmostEqual(lam,1.e-4*np.square(self.h).sum()/self.h.size)
            prior = {"Zero":np.zeros_like(self.old), "Full":self.old,
                     "Diagonal":np.diag(np.linalg.norm(self.old,axis=0))}[method]
            design = np.vstack((self.h/np.sqrt(n), prior/np.sqrt(len(self.old)),
                                np.eye(8)*np.sqrt(lam)))
            target = np.zeros((len(design),self.y.shape[1]))
            target[:n] = self.residual/np.sqrt(n)
            optimum = np.linalg.lstsq(design,target,rcond=None)[0]
            cast, info = m.solve(a,self.rhs,self.w)
            np.testing.assert_array_equal(cast, (self.w+optimum).astype(np.float32))
            self.assertLessEqual(info["stationarity"],1.e-9)
            self.assertLessEqual(info["deployed_stationarity"],1.e-5)
            change = cast-self.w
            cost = np.square(self.residual).sum()/n + m.quadratic(self.g,change) - 2*np.sum(self.rhs*change)
            self.assertAlmostEqual(cost,np.square(self.y-self.h@cast).sum()/n)
            self.assertAlmostEqual(m.quadratic(self.c,change),
                                   np.square(self.old@change).sum()/len(self.old))
            bad = change.copy()
            bad[-1,0] += .01
            for tol in (m.SOLVE_TOL,m.DEPLOY_TOL):
                with self.assertRaises(ValueError):
                    m.stationary(a,bad,self.rhs,tol)

    def test_cast_can_break_stationarity(self):
        # A small increment disappears against a very large float32 baseline.
        with self.assertRaisesRegex(ValueError,"stationarity"):
            m.solve(np.eye(1), np.ones((1,1)), np.full((1,1),1.e10))

    def test_checkpoint_and_features(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(637)
            net = nn.Module()
            net.register_buffer("mean",torch.arange(5,dtype=torch.float32))
            net.register_buffer("std",torch.arange(1,6,dtype=torch.float32))
            net.project = nn.Sequential(nn.Linear(5,7),nn.GELU(),nn.Linear(7,11))
            x = np.arange(40,dtype=np.float32).reshape(8,5)
            h = m.hidden(net,x)
            state = net.state_dict()
            w = m.weights(state)
            direct = net.project((torch.from_numpy(x)-net.mean)/net.std).detach().numpy()
            np.testing.assert_allclose(h@w,direct,atol=2.e-6,rtol=2.e-6)
            a,_,_ = m.system(self.g,self.c,"Full")
            cast,_ = m.solve(a,self.rhs,w)
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                restored,stamp = m.deploy(folder/"ok",state,cast)
                np.testing.assert_array_equal(restored,cast)
                self.assertEqual(set(stamp["changed"]),{"project.2.weight","project.2.bias"})
                self.assertEqual(stamp["sha256"],m.digest(folder/"ok"/"adapter.pt"))
                m.stationary(a,restored-w,self.rhs,m.DEPLOY_TOL)
                cast[-1] = w[-1]
                with self.assertRaisesRegex(ValueError,"tensor changes"):
                    m.deploy(folder/"bad",state,cast)

    def test_slot_order(self):
        rng = np.random.default_rng(220)
        table = rng.normal(size=(8,2048)).astype(np.float32)
        rows = rng.integers(0,8,size=(len(self.h),5))
        w = rng.normal(size=(8,10240))
        rhs, cost = m.statistics(self.h,w,rows,table)
        residual = table[rows].reshape(len(rows),-1)-self.h@w
        np.testing.assert_allclose(rhs,self.h.T@residual/len(rows),atol=1.e-12)
        self.assertAlmostEqual(cost,np.square(residual).sum()/len(rows))


if __name__ == "__main__":
    unittest.main()
