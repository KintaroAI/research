import unittest
from unittest.mock import patch

import fast_opening as run


class Rates(unittest.TestCase):
    def test_timing(self):
        for t in (132,6144,6145,6176,None):
            alarm = run.ma.Alarm()
            trace = [(2.,0.)]*((t or 6177)-1)
            if t:
                trace.append((3., 1.))
            for row in trace:
                alarm.observe(row[1])
            verdict = run.split(trace,alarm)
            self.assertEqual(verdict['autonomous'],t in (6145,6176))
            self.assertEqual(verdict['delay'],t-6144 if t and t>6144 else 0)

    def test_no_known_boundary(self):
        with patch.object(run.cold, 'compete') as call:
            arms,result=run.compare(None,'SG',dict(autonomous=False),None,None,None,None,None)
            call.assert_not_called()
        self.assertEqual(arms,{})
        self.assertTrue(result['stopped'])
        self.assertFalse(result['passed'])

    def test_stop(self):
        alarm = run.ma.Alarm()
        for _ in range(512):
            alarm.observe(0.)
        self.assertEqual(run.split([(0.,0.)]*512,alarm)['reason'],'stopped')

    def test_post_alarm_rates(self):
        import torch
        net = torch.nn.Linear(4,2)
        opt = run.te.optimizer(net)
        original = opt.state_dict()
        for n in (1, 63, 64, 6149):
            trained = run.slow.slow_optimizer(net)
            trained.load_state_dict(original)
            trained.param_groups[0]['lr'] = .001*min(1.,n/64)
            trained.step()
            run.cold.rate(trained,n)
