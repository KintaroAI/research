import unittest

import numpy as np
import torch

import third_text as experiment


class TestThird(unittest.TestCase):
    def test_tape(self):
        tape=experiment.balanced(6144,2704)
        self.assertEqual(tape.sum(),3072)
        np.testing.assert_array_equal(tape,experiment.balanced(6144,2704))
        self.assertFalse(np.array_equal(tape,experiment.balanced(6144,2702)))
        with self.assertRaises(AssertionError):
            experiment.balanced(3,0)

    def test_all_modes(self):
        best=np.array([0,0,0,1])
        tape=np.array([0,1,1,0])
        for mode,choice in zip(experiment.MODES,[np.full(4,-1),tape,best],strict=True):
            experiment.inspect(dict(best=best,choice=choice),mode,tape)
            with self.assertRaises(AssertionError):
                experiment.inspect(dict(best=best,choice=1-choice),mode,tape)

    def test_stopping(self):
        def measure(a=1,b=1,h=1):
            return {'old-S':dict(routed=a),'end-G':dict(routed=b),'H':dict(routed=h)}
        def check(*args,**kwargs):
            return experiment.costs(measure(),measure(*args,**kwargs))
        self.assertTrue(check(.8,1.02,.8)['pass_scores'])
        self.assertFalse(check(.8,1.04,.8)['pass_scores'])
        self.assertFalse(check(h=.98)['pass_scores'])
        self.assertTrue(check(1.16,.5,.5)['stop'])
        self.assertTrue(check(.5,.5,1.16)['stop'])
        self.assertFalse(check(.5,.5,1.14)['stop'])

    def test_one_update_does_not_choose_the_current_forecast(self):
        raw=np.ones((4,128,2))
        raw[:,:,0]=.5
        win=experiment.st.make_trace(raw=torch.tensor(raw),selected=[0]*4)
        random=experiment.st.make_trace(raw=torch.tensor(raw),selected=[1]*4)
        np.testing.assert_array_equal(win['routed'],random['routed'])
        raw[2:,:,0]=2.
        later=experiment.st.make_trace(raw=torch.tensor(raw),selected=[0,0,1,1])
        np.testing.assert_array_equal(later['routed'][:2],win['routed'][:2])
        self.assertEqual(later['best'].tolist(),[0,0,1,1])
