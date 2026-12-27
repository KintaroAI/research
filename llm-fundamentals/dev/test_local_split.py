import types
import unittest
import numpy as np
import local_split as run


class Checks(unittest.TestCase):
    def test_crossing(self):
        for t in (512,6144,6145,6160,6176,None):
            clock=types.SimpleNamespace(first=t,t=t or 6176)
            values=np.full(clock.t,64.)
            if t:
                values[-1]=64.0001
            event=run.timing(values,clock)
            self.assertEqual(event['autonomous'],t in (6145,6160,6176))
            self.assertEqual(event['delay'],max(0,(t or 0)-6144))

    def test_first_only(self):
        alarm=types.SimpleNamespace(first=4,t=4)
        with self.assertRaises(AssertionError):
            run.timing([0.,70.,1.,65.],alarm)

    def test_roles(self):
        visits=[dict(saved_updates=i%2*64,routed=2-i%2) for i in range(32)]
        for key in ('GS','SG'):
            d=run.allocation(key,dict(visits=visits))
            self.assertEqual(d[key[1]],dict(saved=1024,score=1.))
            self.assertEqual(d[key[0]],dict(saved=0,score=2.))

    def test_confirmation(self):
        train,_,_=run.ma.text.corpora()
        for seed in (2701,2811):
            _,hashes=run.local.f60.batches(train,seed)
            for i,k in enumerate('SG'):
                order=run.te.starts(len(train[k]),384,seed+i)
                self.assertEqual(run.te.digest(order.numpy().tobytes()),hashes[k])
