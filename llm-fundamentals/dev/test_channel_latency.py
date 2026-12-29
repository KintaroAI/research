from unittest import TestCase, main

import torch

import channel_latency as driver
from check_channel_latency import summarize


class TestLatency(TestCase):
    def test_aggregation(self):
        rounds = []
        for i in range(7):
            order = driver.ORDER[i:]+driver.ORDER[:i]
            times = {name:{op:[(1+k*.01+i*.001)/(1+index) for k in range(5)]
                     for op in driver.OPS} for index,name in enumerate(driver.ORDER)}
            rounds.append(dict(order=order,times=times))
        timing = dict(rounds=rounds,order=driver.ORDER,replays=32)
        expected = summarize(timing)
        self.assertEqual(driver.analyze(rounds),expected)
        self.assertEqual(expected['decision'],'faster')
        for r in rounds:
            r['times']['Cycle2048']['decode'] = [3.]*5
        self.assertEqual(driver.analyze(rounds),summarize(timing))
        self.assertEqual(driver.analyze(rounds)['decision'],'slower')
        rounds[0]['times']['Cycle2048']['prefill'][3] = float('inf')
        with self.assertRaises(AssertionError):
            driver.analyze(rounds)

    def test_gates(self):
        ok = dict(changed=.1,ablation=.1,max_probability=.03,variation=.049,graph=0.)
        fits = {name:ok.copy() for name in driver.ORDER}
        info = dict(trials=fits,observations=driver.observations(fits))
        driver.admitted(info,{})
        for key,value in dict(changed=0,ablation=0,max_probability=.06,variation=.051,graph=.0001).items():
            fits['Cycle2048'] = dict(ok,**{key:value})
            info['observations'] = driver.observations(fits)
            with self.assertRaises(AssertionError):
                driver.admitted(info,{})

    def test_logit_shape(self):
        self.assertAlmostEqual(float(driver.probabilities(torch.zeros(1,256)).sum()),1.)
        with self.assertRaises(AssertionError):
            driver.probabilities(torch.zeros(1,511,256))


if __name__ == '__main__':
    main()
