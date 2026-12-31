"""F497. Small CPU controls for schedules, masks, causal inputs and decisions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import audit497
import edgefill_io as io
import edgefill_panel as panel
import edgefill_score as score


class TestFill(unittest.TestCase):
    def test_source(self):
        self.assertEqual(panel.SOURCE[0],'data39.json')
        cases = np.arange(216,dtype='<u2')
        previous = np.asarray([cases[1:-1]])
        other = cases+216
        items = [('one',cases),('two',other),('TWO',other),('three',other)]
        count,actual,_ = panel.select(previous,[b'word']*432,items)
        self.assertEqual(count,dict(prior=1,duplicate=1,repeat=1,eligible=1))
        np.testing.assert_array_equal(actual[0],other[1:-1])

    def test_nothing_else(self):
        rows = np.arange(214*5).reshape(5,214)
        altered = rows.copy()
        altered[:,:48] = -1
        altered[:,192:] = -2
        np.testing.assert_array_equal(io.inputs(rows),io.inputs(altered))
        np.testing.assert_array_equal(io.inputs(rows)[:,:48],rows[:,48:96])

    def test_intervene(self):
        bank = torch.arange(6*3*28).reshape(6,3,28)
        displaced = io.intervene(bank)
        for j,arm in enumerate(('DoubleB','DoubleC','DoubleD')):
            v = io.duplicate(bank,arm)
            w = io.duplicate(displaced,arm)
            self.assertTrue(torch.equal(v[:,j],v[:,j+1]))
            self.assertTrue(torch.equal(v[:,0].roll(3,0),w[:,0]))
            self.assertTrue(torch.equal(v[:,2:],w[:,2:]))
            self.assertEqual(torch.equal(v[:,1],w[:,1]),j!=0)

    def test_wire(self):
        raw = torch.linspace(-1,1,28*6,dtype=torch.half).reshape(6,28)
        with TemporaryDirectory() as d:
            f = Path(d)/'leaf.bin'
            q,info = io.send(f,raw,False)
            self.assertEqual(info['size'],6*14)
            actual = np.fromfile(f,dtype='u1').reshape(6,14)
            np.testing.assert_array_equal(audit497.q4(actual),q.numpy())
            with self.assertRaises(AssertionError):
                io.send(f,-raw,True)

    def test_tags(self):
        rows = np.zeros((2,214),dtype='i4')
        rows[0,[0,48,96,144,145,192]] = [4,1,2,3,2,5]
        rows[0,206:] = [1,2,3,4,5,1,7,8]
        rows[1,48] = 7
        rows[1,97] = 8
        freq = np.zeros(10)
        tags = score.groups(rows,np.ones(10,bool),freq)
        independent = audit497.tags(rows,[b'a']*10,freq)
        for k in tags:
            np.testing.assert_array_equal(tags[k],independent[k])
        self.assertEqual(np.flatnonzero(tags['new'][0]).tolist(),[3,7])
        self.assertEqual(np.flatnonzero(tags['earlier'][0]).tolist(),[0])
        self.assertEqual(np.flatnonzero(tags['latest'][0]).tolist(),[2])
        self.assertFalse(tags['middle'].any())
        with self.assertRaises(AssertionError):
            score.qualify(tags)

    def test_gate(self):
        score.checks()
        main = score.PRIMARY
        e = {k:dict(ci95=[.001,.2]) for k in ('Left','Right','earlier_Right','earlier_Left')}
        s = dict(tests={main:'success'},effects={main:e})
        panels = dict.fromkeys(('base','other','novel','fresh'),s)
        self.assertTrue(score.combine(panels)['better_earlier'])
        e['Left']['ci95'][0] = 0
        self.assertFalse(score.combine(panels)['resolved'])
        self.assertEqual(score.combine(panels)['decision'],'success')
        panels['fresh'] = dict(s,tests={main:'negative'})
        self.assertEqual(score.combine(panels)['decision'],'negative')


if __name__=='__main__':
    unittest.main()
