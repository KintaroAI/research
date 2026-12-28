"""F109. Isolate the selection effect and require both absolute gates."""
import unittest
import numpy as np
from absence_score import ARMS, NAMES, P, probes, verdict

class Scores(unittest.TestCase):
    def test_winners(self):
        loss = np.zeros((3072,128,4))
        loss[:,P:,1] = 2*np.log(2.)
        mask = {'Free':np.ones((len(loss),4),bool)}
        saved = {}
        probes(loss, mask, saved)
        loss[0,:P,0] = 1
        loss[0,P:,0] = np.log(2.)
        now = probes(loss, mask, saved)['Free']['S']
        self.assertAlmostEqual(now['delta'], 2/512)
        self.assertAlmostEqual(now['fixed_delta'], 1/512)
        self.assertAlmostEqual(now['winner_effect'], 1/512)
        self.assertEqual(now['changed'], 1)
        self.assertEqual(now['selected'], [511,1,0,0])

    def test_even_free_can_forget(self):
        stream = {a:dict(bpc=1.) for a in ARMS}
        probe = {a:{b:{k:dict(bpc=1.,delta=-.03 if k=='H' else .03)
                       for k in NAMES} for b in ARMS} for a in ARMS}
        self.assertTrue(verdict(probe,stream,3.2)['cheaper_alternative'])
        self.assertFalse(verdict(probe,stream,3.21)['cheaper_alternative'])
        for a in ARMS:
            probe[a][a]['Gio'].update(bpc=1.2,delta=.23)
        result = verdict(probe,stream,3.)
        self.assertTrue(result['relative_pass'])
        self.assertFalse(result['Table']['overall'])
        self.assertFalse(result['cheaper_alternative'])

    def test_crossed_cost_and_acquisition(self):
        stream = {a:dict(bpc=1.) for a in ARMS}
        probe = {a:{b:{k:dict(bpc=1.,delta=0.) for k in NAMES} for b in ARMS} for a in ARMS}
        self.assertFalse(verdict(probe,stream,2.)['cheaper_alternative'])
        probe['Table']['Table']['H']['delta'] = -.15
        probe['Table']['Free']['end-G']['bpc'] = 1.04
        result = verdict(probe,stream,2.)
        self.assertTrue(result['Table']['overall'])
        self.assertFalse(result['relative_pass'])
        self.assertFalse(result['cheaper_alternative'])
