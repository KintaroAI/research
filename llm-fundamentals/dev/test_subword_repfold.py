"""F443. Fixed boundaries, paired visibility and the long observation gap."""
import unittest

import numpy as np

import repfold_panel as panel
import repfold_probe as probe


class Controls(unittest.TestCase):
    def test_hidden(self):
        x = np.arange(352)[None,:]
        packet = dict(active=x[:,64:],before=x[:,:64],eligible=np.ones(1,bool))
        for gap in panel.GAPS:
            expected = np.r_[np.arange(96-gap,224-gap),np.arange(224,320)]
            context = panel.known(packet,gap,[0])
            np.testing.assert_array_equal(context[0],expected)
            altered = x.copy()
            altered[:,224-gap:224] = -1
            altered[:,320:] = -2
            changed = dict(packet,active=altered[:,64:])
            np.testing.assert_array_equal(context,panel.known(changed,gap,[0]))
        with self.assertRaises(AssertionError):
            panel.known(dict(packet,eligible=np.zeros(1,bool)),96,[0])

    def test_verdict(self):
        row = dict(present=[.001,.0001],missing=[0.,-.0005],vsRecent=[0.,-.0009],
                   coverage={'0':[0.,-.01],'32':[0.,-.01]})
        self.assertEqual(probe.decide(row),'success')
        row['coverage']['32'] = [0.,-.011]
        self.assertEqual(probe.decide(row),'inconclusive')
        row['coverage']['32'][0] = -.011
        self.assertEqual(probe.decide(row),'negative')
        row['coverage']['32'] = [0.,-.01]
        row['vsRecent'][1] = -.001
        self.assertEqual(probe.decide(row),'inconclusive')
        row['missing'][0] = -.001
        self.assertEqual(probe.decide(row),'negative')
        row['missing'][0] = 0.
        row['present'][0] = .00099
        self.assertEqual(probe.decide(row),'negative')


if __name__=='__main__':
    unittest.main()
