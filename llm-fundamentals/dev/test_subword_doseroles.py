"""F316. Invented arrays only, with the F302 eligibility and assignment fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import audit316 as audit
import subword_doseroles as run
import test_subword_roletransfer as fixture


def controls():
    fixture.controls()
    valid = dict(forward=.8,backward=.7,same=.7,opposite=.8,withheld=.7,
                 estimate=.75,damaged_max=.70)
    def test(outcome,repairs=308,votes=1229,steps=30000,lower=.001,**edit):
        delta = dict(arguments=dict(estimate=repairs/3072,ci95=[.01,.3]),
                     expanded=dict(estimate=votes/24576,ci95=[lower,.2]))
        expanded = {**valid,**edit}
        verdict = run.judgment(steps,delta,expanded)
        assert verdict==audit.old.judgment(steps,delta,expanded)
        assert verdict['decision']==outcome
    test('success')
    test('negative',repairs=307)
    test('negative',votes=1228)
    test('inconclusive',steps=10000)
    test('inconclusive',lower=0.)
    test('negative',withheld=.5)
    test('negative',backward=.5)
    test('negative',damaged_max=.701)


class DoseRoles(unittest.TestCase):
    def test_controls(self):
        controls()
        a,_,parser = fixture.artificial()
        run.check_parser(a,parser)

    def test_gain(self):
        a,_,_ = fixture.artificial()
        def results(n,votes):
            args = np.arange(3072)<n
            x = np.zeros(12288)
            x[:votes//2] = 1.
            x[votes//2] = (votes%2)/2
            x = x.reshape(1536,2,4)
            return dict(arguments=args,roles_only=args.copy(),expanded=x,joint=.5*x)
        before = results(1073,16000)
        for n,v in [(308,1229),(307,1229),(308,1228),(-2,-3)]:
            after = results(1073+n,16000+v)
            delta = run.score.compare(a,before,after)
            audit.old.compare(a,audit.old.dual.draws(),before,after,delta)
            self.assertAlmostEqual(delta['arguments']['estimate'],n/3072)
            self.assertAlmostEqual(delta['expanded']['estimate'],v/24576)
            y = dict(forward=.8,backward=.6,same=.7,opposite=.7,
                     withheld=.6,estimate=.7,damaged_max=.55)
            verdict = run.judgment(30000,delta,y)
            audit.check_gain(before,after,verdict)
            check = verdict['checks']
            check['arguments'] = not check['arguments']
            with self.assertRaises(AssertionError):
                audit.check_gain(before,after,verdict)

    def test_replay(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            fields = dict(fields=dict(p=dict(correct=1073)))
            payload = {k:dict(fake=np.arange(7)) for k in run.SUFFIXES}
            raw = {'Uniform-'+k:run.old.reader.store(folder,'Uniform-'+k,v,False)
                   for k,v in payload.items()}
            reference = dict(arms=dict(Uniform=fields),raw=raw)
            run.check_uniform(folder,reference,payload,fields)
            with self.assertRaises(AssertionError):
                run.check_uniform(folder,reference,payload,dict(fields=dict(p=dict(correct=1074))))
            payload['packets']['fake'][0] += 1
            with self.assertRaises(AssertionError):
                run.check_uniform(folder,reference,payload,fields)

    def test_invalid_grid(self):
        delta = dict(arguments=dict(estimate=.10,ci95=[.01,.3]),
                     expanded=dict(estimate=.05,ci95=[.01,.2]))
        view = dict(forward=.7,backward=.7,same=.7,opposite=.7,
                    withheld=.6,estimate=.7,damaged_max=.55)
        with self.assertRaises(AssertionError):
            run.judgment(30000,delta,view)


if __name__=='__main__':
    assert __debug__
    unittest.main()
