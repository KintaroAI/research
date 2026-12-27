from copy import deepcopy
import unittest

import second_average as a


class Repeat(unittest.TestCase):
    def setUp(self):
        start=dict(start='x',parameters=4,autonomous=True,alarm='r',delay=5,observed=105)
        self.before=dict(source=3,script=2,alarm_source=4,schedule='ordered',rule='All',
                         data=[1,3],device='gpu',torch='2',seed=1,
                         starts={k:dict(start) for k in ('SG','GS')})
        other=deepcopy(self.before)
        other['seed']=3
        for branch in other['starts'].values():
            branch['start']='y'
        self.reference=other
        self.after=deepcopy(other)

    def test_identity(self):
        a.match(self.before,self.reference,self.after)
        self.after['starts']['GS']['start']='x'
        with self.assertRaises(AssertionError):
            a.match(self.before,self.reference,self.after)

    def test_changed_delay(self):
        self.after['starts']['SG']['delay']+=1
        with self.assertRaises(AssertionError):
            a.match(self.before,self.reference,self.after)

    def test_changed_text(self):
        self.after['data'].reverse()
        with self.assertRaises(AssertionError):
            a.match(self.before,self.reference,self.after)
