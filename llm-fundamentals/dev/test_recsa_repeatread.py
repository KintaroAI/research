"""F549. Preserve pairing, independent cold starts and replication thresholds."""
import unittest
import numpy as np

import recsa_repeatread_stats as stats
from test_recsa_sharedprice import checks as legacy


def checks():
    legacy()
    ix = stats.draws()
    assert ix.shape == (5000,24) and ix[:,:12].max() == 11 and ix[:,12:].min() == 12
    np.testing.assert_array_equal(stats.interval(np.tile(np.arange(128),24),ix),[63.5]*3)
    rows = dict(Shared=dict(present=dict(saved=.95),balanced=.95),
                Three=dict(present=dict(saved=1.),balanced=1.),Pointer=dict(balanced=.6))
    ci = {k:[.003,.001] for k in ('exchange','balanced90','present90','count','wrong',
                                  'balanced_pointer','three')}
    ci.update(extra=[.001,0.,.0019],harm=[.02],present_pointer=[.01],missing_pointer=[-.003,-.003])
    assert stats.decision(rows,ci)['decision']=='success'
    ci['extra'][2] = .002
    assert stats.decision(rows,ci)['decision']=='inconclusive'
    ci['wrong'][0] = .0029
    assert stats.decision(rows,ci)['pointer']=='negative'
    rows['Shared']['balanced'] = .949
    assert stats.decision(rows,ci)['shared']=='negative'


class Cases(unittest.TestCase):
    def test_scores(self):
        checks()


if __name__ == '__main__':
    unittest.main()
