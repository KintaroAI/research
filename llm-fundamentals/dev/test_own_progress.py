"""No data, no GPU and no training for these F119 tests."""
import unittest
from copy import deepcopy

import numpy as np

from own_progress import HISTORY, N, OFFSETS, DURATION, passages, first_trial, eligible
from progress_score import serve, cost, decide, LOG, OLD, SIZE


class Progress(unittest.TestCase):
    def test_changes_only_in_selected_period(self):
        rows = np.zeros((2*N+512,129),np.uint8)
        data = {'Plain':rows, 'rs':rows+1, 'Reverse':rows+2}
        for i,k in enumerate(('rs','Reverse'),1):
            for case in ('Early','Late'):
                r = passages(data,k,case)
                start = HISTORY+OFFSETS[case]
                self.assertEqual(r.shape,(HISTORY+N,129))
                self.assertTrue((r[:start]==0).all())
                self.assertTrue((r[start:start+DURATION]==i).all())
                self.assertTrue((r[start+DURATION:]==0).all())
        self.assertFalse(rows.any())

    def test_signal_only_on_observed_suffixes(self):
        moving = np.zeros((192,128),np.float32)
        trials = np.full((3,32,128), .029*LOG, np.float32)
        trials[:,:,:32] = 90.
        self.assertIsNone(first_trial(moving,trials))
        trials[1:,:,32:] = .031*LOG
        self.assertEqual(first_trial(moving,trials),128)
        self.assertIsNone(first_trial(moving[:64],trials[:1]))
        self.assertFalse(eligible(None,276))
        self.assertFalse(eligible(276,276))
        self.assertTrue(eligible(320,276))
        self.assertFalse(eligible(277+DURATION,276))

    def test_prefix_controls_updates_but_not_suffix_mixture(self):
        old = np.ones((3,128))*LOG
        moving = 2*old
        saved = moving.copy()
        saved[0] = 0.
        saved[1,:32] = 0.
        saved[2,32:] = 0.
        result = serve(old,moving,saved,np.array([False,True,True]),
                       {j:slice(j,j+1) for j in range(3)})
        self.assertAlmostEqual(result[0]['pair'],2)
        self.assertIsNone(result[0]['saved'])
        self.assertAlmostEqual(result[1]['pair'],2)
        self.assertEqual(result[1]['wins'],1)
        self.assertAlmostEqual(result[2]['pair'],1/96)
        self.assertAlmostEqual(result[2]['bank'],np.log2(3)/96)
        self.assertEqual(result[2]['wins'],1)

    def test_outcomes_from_observed_targets(self):
        slow = np.ones((2,128))*LOG
        fast = slow.copy()
        fast[:,32:80] *= 2
        slow[:,80:] *= 2
        z = serve(fast,slow,fast,np.ones(2,bool),{'all':slice(None)})['all']
        self.assertAlmostEqual(z['pair'],1.5)
        self.assertEqual(z['wins'],0)
        self.assertGreater(z['pair'],1)

    def test_extra_for_trial_and_stored_optimizers(self):
        mask = np.ones((N,2),bool)
        z = cost('Winner',320,mask,dict(available=N-320,wins=100))
        self.assertEqual(z['trial_targets'],5*32*128)
        self.assertEqual(z['moving_updates'],N-100)
        self.assertEqual(z['active_bytes'],6*4*SIZE)
        self.assertEqual(z['extra_for_bank'],160*N)
        quiet = cost('Winner',None,mask,dict(available=0,wins=0))
        self.assertEqual(quiet['targets'],192*N)
        self.assertEqual(quiet['peak_bytes'],2*quiet['active_bytes'])
        self.assertEqual(cost('None',320,mask,dict(available=0,wins=0))['targets'],128*N)

    def test_costly_forgetting_cannot_hide_in_secondary_bank(self):
        p = {k:dict(pair=2.,bank=1.,original=1.) for k in (*OLD,'H','changed')}
        arm = dict(probes={j:deepcopy(p) for j in range(3)},
                   online={k:dict(pair=1.) for k in ('back','return','change')})
        arm['probes'][0]['changed']['pair'] += .5
        arms = {k:deepcopy(arm) for k in ('None','Winner','Always','Store')}
        arms['Always']['probes'][2]['changed']['pair'] += .2
        arms['None']['probes'][1]['H']['pair'] += .2
        self.assertTrue(all(decide(arms,320,276).values()))
        arms['Winner']['probes'][1]['H']['pair'] += .04
        self.assertFalse(decide(arms,320,276)['passed'])
        self.assertTrue(decide(arms,320,276)['old'])
        self.assertFalse(decide(arms,448,276)['timely'])
