import unittest
import torch
import average_alarm as avg


class Check(unittest.TestCase):
    def test_half_life(self):
        model = torch.nn.Linear(1,1,bias=False)
        model.weight.data.zero_()
        tracker = avg.Average(model)
        model.weight.data.fill_(1.)
        for _ in range(32):
            tracker.tick(model,[0.,0.])
        self.assertAlmostEqual(tracker.shadow.weight.item(),.5,places=6)
        self.assertEqual(model.weight.item(),1.)
        self.assertFalse(tracker.shadow.weight.requires_grad)

    def test_trigger_update_included_then_frozen(self):
        model = torch.nn.Linear(1,1,bias=False)
        model.weight.data.zero_()
        tracker = avg.Average(model)
        for _ in range(131):
            tracker.tick(model,[0.,0.])
        model.weight.data.fill_(1.)
        tracker.tick(model,[2.,0.])
        tracker.tick(model,[2.,2.])
        self.assertAlmostEqual(tracker.saved['raw']['weight'].item(), avg.RATE, places=7)
        self.assertAlmostEqual(tracker.saved['excess']['weight'].item(),1-(1-avg.RATE)**2,places=7)

    def test_gate(self):
        rows = {k:{m:dict(step=None if k[0]==k[1] else 2056, worst_cost=.03)
                   for m in avg.MEASURES} for k in avg.ma.ORDER}
        self.assertEqual(avg.decide(rows)[1],'raw')
        rows['HG']['excess']['step']=None
        self.assertEqual(avg.decide(rows)[1],'excess')
        rows['GS']['excess']['worst_cost']=.030001
        rows['SS']['raw']['step']=2049
        self.assertIsNone(avg.decide(rows)[1])
