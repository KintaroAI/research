from copy import deepcopy
import unittest
import numpy as np
import recruit as rc


class TestRecruit(unittest.TestCase):
    def test_fresh(self):
        for key in ('SG','GS'):
            seq = list(rc.stream(key))
            pre = [(key[0],i) for i in range(256)]
            self.assertEqual(len(set(pre + seq)),1280)
            self.assertEqual(''.join(k for k,j in seq), key[1]*512+(key[0]*64+key[1]*64)*4)
            self.assertTrue(all(0<=j<1024 for k,j in seq))

    def test_first_crossing(self):
        values = [(1.,0.)]*256 + [(1.,.25)]*4
        alarm = rc.ma.Alarm()
        for raw, adjusted in values:
            alarm.observe(adjusted)
        first = rc.check_alarm(values, alarm.first)
        self.assertEqual(first['step'],258)
        self.assertTrue(rc.check_split(first, True))
        self.assertFalse(rc.check_split(first, False))
        self.assertFalse(rc.check_split(None, True))
        for i, good in [(256,False), (257,True), (288,True), (289,False)]:
            self.assertEqual(rc.check_split({'step':i},True),good)

    def test_rule(self):
        self.assertIsNone(rc.allocation('winner'))
        self.assertEqual(rc.allocation('fixed'),0)
        self.assertEqual(rc.allocation('labeled','G','S'),0)
        self.assertEqual(rc.allocation('labeled','S','S'),1)

    def test_decision(self):
        probe = {name+'-'+k:dict(routed=2.) for name in ('old','end') for k in 'SG'}
        arms = {arm:dict(probes={'512':deepcopy(probe), '1024':deepcopy(probe)},
                         returns=1.5 if arm=='winner' else 1.55) for arm in rc.ARMS}
        def verdict(auto=True):
            return rc.decision('SG', dict(autonomous=auto), arms, probe)
        self.assertTrue(verdict()['passed'])
        self.assertFalse(verdict(False)['passed'])
        for key in probe:
            for point, tests in arms['winner']['probes'].items():
                tests[key]['routed']+=.04
                self.assertFalse(verdict()['passed'])
                tests[key]['routed']-=.04
        arms['fixed']['returns']=1.51
        self.assertFalse(verdict()['passed'])
        del arms['labeled']['probes']['1024']
        self.assertTrue(verdict()['stopped'])

    def test_causality(self):
        x = np.random.default_rng(4).random((5,128,2))
        first = rc.slow.win.scores(x)['routed']
        x[2,15:,0]*=8
        second = rc.slow.win.scores(x)['routed']
        np.testing.assert_array_equal(first[:271],second[:271])
        self.assertNotEqual(first[271],second[271])


if __name__=='__main__':
    unittest.main()
