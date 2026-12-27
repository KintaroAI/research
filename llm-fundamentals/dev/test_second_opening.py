import unittest
from copy import deepcopy
import second_opening as second


class Repeat(unittest.TestCase):
    def test_seed(self):
        self.assertNotEqual(second.SEED,second.pilot.te.SEED)
        self.assertEqual(second.pilot.local.schedule(second.TRIAL)[0],second.SEED)

    def test_contract(self):
        before=dict(starts={k:dict(start='a',parameters=12) for k in ('SG','GS')},script=1,source=2,
                    alarm_source=3,data=dict(base=1,raw=2,shuffled=3,schedule=dict(S=1,G=2)))
        after=deepcopy(before)
        after.update(seed=2841,schedule='trial2841')
        for row in after['starts'].values():
            row['start']='b'
        with self.assertRaises(AssertionError):
            second.compare(before,after)
        after['data']['schedule']=dict(S=3,G=4)
        second.compare(before,after)
        after['data']['shuffled']=4
        with self.assertRaises(AssertionError):
            second.compare(before,after)
