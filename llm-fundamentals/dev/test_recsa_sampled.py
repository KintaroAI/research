import unittest
import recsa_sampled as study
from recsa_rolltime import order,costs


class Sampled(unittest.TestCase):
    def test_schedule(self):
        study.controls()
        self.assertEqual(len(set(study.CASES)),7)
        self.assertEqual(sum(k for n,k,seed in study.CASES),3584)

    def test_pair(self):
        for start in range(2):
            values = dict(before=[3],after=[3],draw=1.)
            rows = []
            for i in range(8):
                pairs = {}
                for arm,scale in [('Dense',3),('Learned',2)]:
                    values[arm] = dict(allocation=scale,prefill=1.,prepare=1.,initial=1.,capture=.5)
                    pairs[arm] = dict(wall=scale*(i+1),event=scale)
                rows.append(dict(first=order(i+start)[0],results=pairs))
            values['series'] = rows
            self.assertEqual(costs(values,start)['wall'],1.5)
            self.assertAlmostEqual(costs(values,start)['gross'],7/6)
            values['after'].append(8)
            self.assertRaises(AssertionError,costs,values,start)


if __name__=='__main__':
    unittest.main()
