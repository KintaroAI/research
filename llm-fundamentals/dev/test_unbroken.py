import unittest
from unittest.mock import patch
import numpy as np
import unbroken as u


class Unbroken(unittest.TestCase):
    def test_continue_each_source(self):
        labels = np.repeat([0,1,0,1],10)
        probes = dict(S=b'.0123456789abcdefghij',G=b'.ABCDEFGHIJ0123456789')
        raw, r = u.continuous('ordered',probes,labels)
        self.assertEqual(raw,b'0123456789ABCDEFGHIJabcdefghij0123456789')
        self.assertEqual(r['switch'].sum(),3)
        np.testing.assert_array_equal(r['intact'],[True,True]+([False]*8+[True]*2)*3)
        np.testing.assert_array_equal(r['offset'][12:22],np.arange(10,20))

    def test_cut_without_switch(self):
        labels = np.repeat([0,1],20)
        probes = dict(S=b'a'*20,G=b'g'*20)
        with patch.object(u.text,'permuted',side_effect=lambda k,v:v), patch.object(u.text,'BLOCK',10):
            raw, r = u.continuous('chunks', probes, labels)
            self.assertEqual(raw,b'a'*20+b'g'*20)
            self.assertEqual(r['switch'].sum(),1)
            self.assertEqual(r['intact'].sum(),8)

    def test_signed_contribution(self):
        d = {k:np.ones(10) for k in u.ec.ARMS}
        d['Hybrid'][0]=4
        d.update(label=np.arange(10)%2,switch=np.arange(10)==8,intact=np.arange(10)>0)
        s=u.summarize(d)
        self.assertEqual(s['cut']['contribution'],.3)
        self.assertEqual(s['all']['margin'],.3)

    def test_both_orders_required(self):
        def row(a,b):
            return {k:dict(all=dict(margin=v),switches=3) for k,v in zip(u.CONDITIONS,[a,.014,b])}
        for a,b,ok in [(0,.025,True),(.01,.021,False), (0,.019,False), (0,-.001,False)]:
            r=u.decision(dict(S=row(0,.03), G=row(a,b)))
            self.assertEqual(r['passed'],ok)
            self.assertFalse(r['skip'])
        self.assertTrue(u.decision(dict(S=row(0,-.1),G=row(0,0)))['skip'])
