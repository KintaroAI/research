"""Check sparse backward and thresholds independently of GPU qualification."""
import unittest
import recsa_adapt as fit


def boundaries():
    def case(n=350,bits=2.015,change=.03,lb=.01,wins=.01):
        r = dict(Dense=dict(wins=380,bits=2.),
                 Learned=dict(wins=n,bands=[95,85,n-180],bits=bits))
        return fit.decision(r,((wins,0.,.04),(change,lb,.06)))
    assert case()['decision']=='success'
    assert case(n=341)['decision']=='negative'
    assert case(bits=2.021)['decision']=='negative'
    assert case(lb=-.001)['decision']=='inconclusive'
    assert case(change=.019)['adaptation']=='negative'
    assert case(wins=-.011)['adaptation']=='negative'


class TestTune(unittest.TestCase):
    def test_gradients(self):
        fit.through_summary('cpu')

    def test_decide(self):
        boundaries()


if __name__=='__main__':
    unittest.main()
