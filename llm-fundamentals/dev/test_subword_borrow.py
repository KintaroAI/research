"""F317. Small deterministic qualification, packet and edit controls."""
import os
from pathlib import Path
import unittest

import numpy as np
import audit288 as audit
import subword_borrow as b
from subword_borrow import panel


class Transfer(unittest.TestCase):
    def test_decisions(self):
        b.check()
        for k in ('Plain','Inverse','Unrelated'):
            tests = {j:dict(estimate=.26,ci95=[.01,.28]) for j in ('Plain','Inverse','Unrelated','own')}
            tests[k]['estimate'] = .249
            self.assertEqual(b.verdict(True,.90,tests),'negative')
            tests[k].update(estimate=.26,ci95=[0,.43])
            self.assertEqual(b.verdict(True,.90,tests),'negative')

    def test_same_sender(self):
        rng = np.random.default_rng(13)
        ref,x = [panel.project(rng.normal(size=(panel.N,2,256)),None) for _ in range(2)]
        shifted = b.borrow(ref,x)
        direct,ops = panel.edits(ref,x,None,False)
        for k,v in shifted.items():
            np.testing.assert_array_equal(v,direct[k])
        self.assertAlmostEqual(b.alignment(ops['Direct'],ops['Direct']),1.)
        self.assertAlmostEqual(b.alignment(ops['Inverse'],ops['Direct']),-1.)

    def test_coordinate_shift(self):
        rng = np.random.default_rng(73)
        old = panel.project(rng.normal(size=(panel.N,2,256)),None)
        donor = audit.meaning(audit.vectors(old,None))
        other = panel.project(rng.normal(size=(panel.N,2,256)),None)
        dest = audit.vectors(other,None)
        for k,packet in b.borrow(old,other).items():
            audit.check_packet(dest+donor[k][np.arange(panel.N)//64],packet,None)
            self.assertFalse(np.array_equal(packet,other))

    @unittest.skipUnless(os.environ.get('F257_CORPUS'),'needs corpus tokenizer')
    def test_panel(self):
        ref,test = panel.panel(Path(os.environ['F257_CORPUS']))
        b.scores.controls(ref,test)
        good = b.original.qualification(ref,test,ref,test)
        self.assertTrue(good['qualified'])
        damaged = test.copy()
        damaged[panel.POSITIONS==3,0] = 0
        self.assertFalse(b.original.qualification(ref,test,ref,damaged)['qualified'])


if __name__=='__main__':
    unittest.main()
