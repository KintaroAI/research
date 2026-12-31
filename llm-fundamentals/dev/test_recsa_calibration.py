"""F542. Synthetic controls for prior scores, stratum matching and criteria."""
import unittest

import numpy as np

import recsa_calibration_stats as stats

eq = np.testing.assert_array_equal


def checks():
    x = np.arange(256*3,dtype='f8').reshape(256,3)
    fixed = np.array([1.e4,1.,2.])
    anchor = np.array([.5,4.,.5])
    a = stats.route(x,fixed,anchor)
    eq(a['Anchor'],x>anchor)
    eq(a['Fixed'],x>fixed)
    eq(a['Past'][:8],a['Fixed'][:8])
    assert not a['Past'][:8,0].any() and a['Past'][8,0]
    eq(a['past'][8],(x[3]+x[4])/2)
    eq(a['past'][65],(x[32]+x[33])/2)
    eq(a['past'][128],fixed)
    eq(a['past'][136],(x[131]+x[132])/2)
    broken = x.copy()
    broken[58:] *= -1
    b = stats.route(broken,fixed,anchor)
    eq(b['past'][:59],a['past'][:59])
    eq(b['Past'][:58],a['Past'][:58])
    broken[:128] = 99
    broken[128:] = x[128:]
    c = stats.route(broken,fixed,anchor)
    eq(c['Past'][128:],a['Past'][128:])
    assert not c['Past'][8:128].any()
    # Calls are respectively 1/2 and 0/2 among present rows by bank.
    # In missing rows the rates are 0/2 and 2/2.
    present = np.array([[[1,1,0,0]],[[0,0,1,1]]],bool)
    call = np.array([[[1,0,0,0]],[[1,1,0,0]]],bool)
    gain = np.array([[[4.,2.,3.,5.]], [[-3.,2.,7.,1.]]])
    table,values = stats.summarize(call,gain,present,present,np.zeros((5,1),'i4'))
    assert table['calls'] == 3 and table['positions'] == 127*8+985*3
    assert table['missing_calls'] == 2 and table['harmed'] == 1 and table['worst'] == 96.
    assert table['random'] == 2/8 and values['over_random'][0] == 1/8
    assert values['balanced'][0] == 3/8 and values['present'][0] == 1
    draw = stats.sample(1536)
    assert draw.shape == (5000,12) and draw[:,:6].max() == 5 and draw[:,6:].min() == 6
    a = dict(present=[.85],balanced=[.8],over_random=[.01,.001],rate=[.45],
             harmed=50,missing=[0.,-.0049])
    base = dict(present=[1.],balanced=[1.],harmed=100)
    data = dict(overall=dict(PastAfter=a,Always=base),late=dict(PastAfter=dict(rate=[.55])))
    effects = {k:[.2,.01] for k in ('shift','present75','balanced70','prevented')}
    assert stats.decision(data,effects)['decision'] == 'success'
    effects['present75'][1] = 0.
    assert stats.decision(data,effects)['decision'] == 'inconclusive'
    a['harmed'] = 51
    assert stats.decision(data,effects)['decision'] == 'negative'


class Controls(unittest.TestCase):
    def test_causal(self):
        checks()


if __name__ == '__main__':
    unittest.main()
