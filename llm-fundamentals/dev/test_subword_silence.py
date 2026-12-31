"""F483 hand-checked controls."""
import numpy as np
import silence_rule as rule


def tests():
    threshold = rule.calibrate(np.tile(np.arange(1536),(6,1)))
    assert threshold==1520
    gap = np.tile(np.arange(768),4)
    s = rule.assignment('Selective',gap,5,10)
    assert s[10]==0 and s[11]==.75
    assert (s==.75).sum()==4*757
    z = rule.assignment('Reversed',gap,5,10)
    np.testing.assert_array_equal(z.reshape(4,-1)[:,384:],s.reshape(4,-1)[:,:384])
    a,b = np.ones((4,32)),np.full((4,32),6.)
    prior = np.array([0,.0625,.75,1.])
    m = rule.read(a,b,prior)
    np.testing.assert_array_equal(m['Weight'][[0,3]],np.vstack((np.zeros(32),np.ones(32))))
    assert abs(32*m['Gain'][2]+2)<1.e-12
    np.testing.assert_array_equal(m['Positions'],[823,950,950,887])
    a[:,13:] = 10.
    r = rule.read(a,b,prior)
    np.testing.assert_array_equal(r['Cost'][:,:13],m['Cost'][:,:13])
    np.testing.assert_array_equal(r['Weight'][:,:14],m['Weight'][:,:14])
    ci = dict(retained=[.01,.005],permissions=[.02,.01,.03],harmed=[.02],
              missing=[0.,-.001],assignments=[.04,.01])
    assert set(rule.judge(ci,2).values())=={'success'}
    assert rule.judge(ci,2.01)['transfer']=='negative'
    ci['permissions'][2] = .031
    assert rule.judge(ci,2)['transfer']=='inconclusive'
    ci['assignments'][0] = .029
    assert rule.judge(ci,2)['assignment']=='negative'


if __name__=='__main__':
    tests()
    print('F483 order statistics, assignment, causal weights, costs and gates passed.')
