"""F00070 small synthetic controls. The audit also checks real archived weights."""
import unittest

import numpy as np
import torch

import identical_endings as exp


class HiddenStreams(unittest.TestCase):
    def test_shifts_do_not_restart(self):
        p = {'S':b'a'*65537,'G':b'b'*65537}
        for b in (32,256):
            raw, labels = exp.stream(p,b,'G')
            self.assertEqual(len(raw),131072)
            self.assertEqual(np.bincount(labels).tolist(),[65536,65536])
            rows = exp.f42.samples(raw)
            for j in range(9):
                np.testing.assert_array_equal(rows[b+j-8],[2]*(8-j)+[1]*(1+j))
            self.assertEqual(raw[-1:],b'a')

    def test_actions_are_causal(self):
        frozen = torch.randn((2,3935),generator=torch.Generator().manual_seed(70))*.25
        nets = [frozen[:1],frozen[1:]]
        table = exp.f42.dispatch()
        before = b' abcd abcdfghijklm '
        after = before[:12]+b'zzzzzzz'
        result = []
        for text in (before,after):
            rows = exp.f42.samples(text)
            scores = exp.forecast(rows[:,:8],table,nets)
            obs = exp.observed(scores,rows[:,8])
            d = exp.predict(obs)
            result.append((scores,d))
        np.testing.assert_array_equal(result[0][0][:5],result[1][0][:5])
        np.testing.assert_array_equal(result[0][1]['prior'][:5],result[1][1]['prior'][:5])
        self.assertNotEqual(result[0][1]['prior'][5],result[1][1]['prior'][5])

    def test_filter_and_hard(self):
        costs = np.array([[2.,1.],[1.,2.],[4.,4.]])
        d = exp.predict(costs)
        self.assertEqual(d['prior'][0],.5)
        self.assertEqual(d['Hard'][0],2.)
        self.assertAlmostEqual(d['Filter'][0],-np.log2(.375))
        self.assertAlmostEqual(d['prior'][1],exp.HAZARD+(1-2*exp.HAZARD)*2/3)
        np.testing.assert_array_equal(d['S4'],costs[:,0])

    def test_training_sets(self):
        training = {'S':(np.array([1,1,2,3,3,4]),np.array([1,1,3,1,2,5])),
                    'G':(np.array([1,2,2,3,3,9]),np.array([2,3,3,2,3,7]))}
        labels = exp.histories(training,np.array([1,2,3,4,6,7,9]))
        self.assertEqual(labels['conflict'].tolist(),[1])
        self.assertEqual(labels['compatible'].tolist(),[2])

    def test_equal_weight_each_history_and_source(self):
        ids = np.array([0,0,0,1,1,1,1])
        label = np.array([0,0,1,0,1,1,0])
        valid = np.array([1,1,1,1,1,1,0],bool)
        values = {k:np.arange(7) for k in exp.FIELDS}
        case = exp.context_test(values,ids,label,valid,np.array([0,1]))
        self.assertEqual(case['S']['Equal'],(.5+3)/2)
        self.assertEqual(case['G']['Filter'],(2+4.5)/2)
        self.assertEqual(case['mean']['Hard'],(.5+3+2+4.5)/4)

    def test_limits_and_stop(self):
        value = {'overall':{'all':dict(S4=1.125,G4=1.25,Equal=1.125,Filter=1.)},
                 'conflict':dict(histories=20,mean=dict(Equal=1.5,Filter=1.25))}
        mock = {'20000':{'256-S':value,'256-G':value}}
        self.assertTrue(exp.decide(mock)['passed'])
        value['conflict']['histories'] = 19
        self.assertFalse(exp.decide(mock)['passed'])
        value['overall']['all']['Filter'] = 1.125
        self.assertTrue(exp.decide(mock)['stop_short'])


if __name__=='__main__':
    unittest.main()
