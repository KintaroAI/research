"""F206 synthetic CPU checks. Never load a captured query in these tests."""
import unittest
from unittest.mock import patch
import numpy as np

import attention_credit as r
import attention_replay as a
import audit206


def sample(n=8192):
    return np.random.default_rng(5206).normal(size=(n,3,64))


class Tests(unittest.TestCase):
    def test_admission_controls(self):
        uniform,spike = r.fixtures()
        self.assertLess(uniform,1e-10)
        self.assertGreater(spike,.1)
        self.assertLess(max(r.controlled(sample(),4127)),1e-10)

    def test_budgets(self):
        limits = r.thresholds(np.random.default_rng(206).random((512,2)))
        for c,d in [(0,0),(21,3840),(25,7808),(45,640000)]:
            for name in r.LIVE:
                w = r.Wallet(name,c,d,limits,206)
                choices = [w.choose((i/128.,.4)) for i in range(128)]
                layout = np.broadcast_to([c,d,49,280],(128,4))
                work = r.work(layout,np.array(choices),name)
                self.assertEqual(work['balance'].min()>=0,True)
                self.assertEqual(work['balance'][-1],w.balance)
                self.assertEqual(work['units'].sum()+w.balance,(49+560+16*c)*128)
                if name.startswith('Exact') and c in (21,25):
                    self.assertEqual(choices.count(0),1)
                else:
                    self.assertNotIn(0,choices)
                    self.assertEqual(w.balance,0)
                with self.assertRaises(ValueError):
                    w.choose((.1,.1))
        with self.assertRaises(AssertionError):
            r.work(np.array([[25,7808,49,288]]),np.array([16]),'Disagree')

    def test_stream(self):
        pre = a.Prefix(8192,64)
        z = sample()
        pre.extend(z[:8064,1:])
        limits = r.thresholds(np.random.default_rng(206).random((512,2)))
        wallet = r.Wallet('Exact',25,7808,limits,206)
        for i in range(8064,8192):
            pre.extend(z[i:i+1,1:])
            reader = r.Reader(pre,z[i,0])
            answer,parts,balance = r.spend(pre,z[i,0],wallet)
            self.assertGreaterEqual(balance,0)
            y,x,w,p = answer
            self.assertAlmostEqual(p.sum(),1)
            self.assertEqual(w.sum(),i+1)
            if parts==0:
                ref = a.dense(z[i,0],z[:i+1,1:])[1]
            else:
                mem = a.Memory(pre)
                cells = a.descent(z[i,0],mem,4,parts=parts)
                ref = a.attend(z[i,0],mem,cells,4)[0]
            np.testing.assert_allclose(y,ref,rtol=0,atol=1e-10)
        self.assertEqual(reader.c,25)
        self.assertEqual(reader.d,7808)
        self.assertEqual(reader.probes,49)
        self.assertEqual(wallet.balance,584)

    def test_exact_budget_and_no_future(self):
        signal = np.random.default_rng(411).random((128,2))
        limits = r.thresholds(signal)
        def picks(name,s):
            w = r.Wallet(name,25,7808,limits,206)
            return [w.choose(v) for v in s]
        for name in r.LIVE:
            x = signal.copy()
            x[61:] = 0
            self.assertEqual(picks(name,x)[:61],picks(name,signal)[:61])
        self.assertEqual(np.flatnonzero(np.array(picks('Periodic',signal))==16).tolist(),
                         list(range(3,128,4)))
        z = np.zeros_like(signal)
        self.assertEqual(picks('Reverse',z)[3],16)
        self.assertEqual(picks('Disagree',z)[3:7],[4,4,4,16])

    def test_inactive_keys(self):
        z = sample(512)
        pre = a.Prefix(512,64)
        pre.extend(z[:385,1:])
        m = r.Reader(pre,z[384,0])
        baseline = m.gate()
        # The four-way votes depend on keys alone.
        pre.tree[:,1] = np.nan
        self.assertEqual(baseline,r.Reader(pre,z[384,0]).gate())
        pre.extend(z[385:386,1:])
        with self.assertRaises(ValueError):
            m.gate()
        with self.assertRaises(ValueError):
            m.answer(16)

    def test_independent(self):
        raw = sample().astype(np.float32)
        calibration = raw[::-1].copy()
        def synthetic(folder,case,l,h):
            return (raw if case.startswith('report') else calibration),None
        with patch.object(r.a,'load_head',synthetic):
            data = r.job(('synthetic',1461,0,0))
        errors = ((data['answers']-data['targets'][:,:,None])**2).sum(-1)
        for j,start in enumerate(r.WINDOWS):
            y,tv,signal,(c,d,probes) = audit206.direct(raw,start)
            np.testing.assert_allclose(y,data['answers'][j,0,:3],rtol=0,atol=1e-10)
            np.testing.assert_allclose(tv,data['tv'][j,0,:3],rtol=0,atol=1e-10)
            np.testing.assert_allclose(signal,data['signals'][j,0],rtol=0,atol=1e-10)
            np.testing.assert_array_equal([c,d,probes],data['layout'][j,0,:3])
            for k,name in enumerate(r.NAMES):
                expected = audit206.predict(name,c,d,data['validation'],data['signals'][j],
                                            errors[j],[206,1461,0,0,j])
                np.testing.assert_array_equal(expected,data['choices'][j,:,k])

    def test_oracle(self):
        rng = np.random.default_rng(206)
        e = rng.random((128,4))
        for exact in (False,True):
            choices = r.oracle(e,25,7808,exact)
            actual = r.gather(e,choices)
            for first,end,v in r.schedule(25,7808,exact):
                interval = e[first:end]
                best = interval[:,0].sum()+np.min(interval[:,r.LEVELS.index(v)]-interval[:,0])
                self.assertAlmostEqual(actual[first:end].sum(),best)


if __name__=='__main__':
    unittest.main()
