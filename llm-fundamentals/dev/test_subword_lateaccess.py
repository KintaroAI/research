"""F490. Test every decision with synthetic data before reading new outcomes."""
import numpy as np

import lateaccess_rule as policy
from lateaccess_data import CUTS

eq = np.testing.assert_array_equal


def fixture():
    lead = np.array([0., 0., CUTS['cut'], 40., 0., 0., CUTS['old'], 50.])
    a = np.full((8, 32), 4.)
    b = np.full_like(a, 5.)
    b[[0, 4], :8] = 2.
    b[[0, 3], 8:] = 1.
    b[[2, 6], 8:] = 2.
    right = np.arange(8) < 4
    return dict(recent=a, candidate=b, lead=lead, right=right, offer=right)


def test_mechanism():
    data = fixture()
    table, rows, _ = policy.one(data, CUTS, False, 4)
    late = rows['Late']
    approved = np.array([3,7])
    after = np.array([0,4])
    refused = np.array([1,2,5,6])
    eq(np.where(late['Initial'] > 0)[0], approved)
    eq(np.where(late['Second'] > 0)[0], after)
    eq(late['Weight'][after,8], [.75,.75])
    eq(late['Weight'][after,:8], np.zeros((2,8)))
    eq(late['Cost'][refused], data['recent'][refused])
    assert late['Gain'][0] > 0 > late['Gain'][4]
    assert rows['LateSoft']['Weight'][4,8] == .0625
    assert rows['Soft']['Initial'][6] == .0625 and rows['Selective']['Initial'][2] == 0.
    assert rows['Recalibrated']['Initial'][2] == .0625 and rows['Silent']['Initial'][2] == .75
    eq(late['Positions'], [950,926,926,950,950,926,926,950])
    eq(rows['Selective']['Positions'], [823,823,823,950,823,823,823,950])
    eq(rows['LateSoft']['Positions'], np.full(8,950))
    eq(np.where(rows['Rotate']['Second'] > 0)[0], [1,5])
    summary = table['rows']['Late']
    assert summary['late']['n'] == 2 and summary['late']['wrong'] == summary['late']['hurt'] == 1
    assert summary['held'] == 4 and summary['high'] == 4
    assert summary['worst'] < 2 and summary['positions'] == table['rows']['Rotate']['positions']
    assert 0 < summary['gross'] < .0625
    for row in table['rows'].values():
        assert abs(row['first']+row['last']-row['gain']) < 1e-12
    exact = np.full(8, policy.BARRIER)
    exact[1] = np.nextafter(policy.BARRIER, np.inf)
    decision = dict((p,second) for p,_,second in policy.grants(np.zeros(8), exact, CUTS, 4))
    eq(np.flatnonzero(decision['Late']), [1])


def test_causality():
    data = fixture()
    before = policy.one(data, CUTS, False, 4)[1]['Late']
    for t in (8,9,10,11,16,23,29,31):
        other = fixture()
        other['candidate'][:,t:] += 50.
        other['recent'][:,t:] += 5.
        after = policy.one(other, CUTS, True, 4)[1]['Late']
        eq(before['Cost'][:,:t], after['Cost'][:,:t])
        eq(before['Weight'][:,:t+1], after['Weight'][:,:t+1])
        eq(before['Second'], after['Second'])
        assert (-32*after['Gain']).max() <= 2+1.e-10
    # Alter the eighth shadow result. The first eight issued prices remain Recent.
    data['candidate'][0,7] += 25.
    other = policy.one(data, CUTS, False, 4)[1]['Late']
    eq(other['Cost'][0,:8], before['Cost'][0,:8])
    assert other['Weight'][0,8] == 0.


def test_decisions():
    ok = dict(soft=[.010,.003,.020], margin=[.005,.001,.010],
              permission=[.02,.01,.03], harmed=[.02,.01,.03],
              missing=[-.001,-.002,.001], incremental=[.01,.001,.02],
              rotation=[.01,.001,.02], missing_diff=[-.0004,-.001,.001])
    assert set(policy.decide(ok,2.).values()) == {'success'}
    for name in ('permission','harmed'):
        assert policy.decide(dict(ok,**{name:[.031,.02,.04]}),2.)['transfer'] == 'negative'
        assert policy.decide(dict(ok,**{name:[.029,.02,.04]}),2.)['transfer'] == 'inconclusive'
    assert policy.decide(dict(ok,soft=[.009,.003,.020]),1.)['transfer'] == 'inconclusive'
    assert policy.decide(dict(ok,incremental=[0.,-.01,.02]),2.)['helpful'] == 'negative'
    assert policy.decide(dict(ok,rotation=[.01,0.,.02]),2.)['helpful'] == 'inconclusive'
    assert policy.decide(dict(ok,missing_diff=[-.002,-.003,.02]),2.)['helpful'] == 'negative'
    assert policy.decide(ok,2.000001)['transfer'] == 'negative'
    rows = {name:dict(decision=policy.decide(ok, 2.)) for name in policy.PRIMARY}
    rows['F476']['decision']['transfer'] = 'negative'
    assert policy.joint(rows) == dict(transfer='negative', helpful='success')


def test_end_to_end():
    present, missing = fixture(), fixture()
    missing['right'][:] = False
    for prefix in ('candidate','recent'):
        missing[prefix][:] = 4.
    data = dict(Present=present,Missing=missing)
    fields, report = policy.study(data, CUTS, False, 4, 100)
    replay, other = policy.study(data, CUTS, True, 4, 100)
    assert report == other and report['decision']['transfer'] == 'negative'
    for k, arr in fields.items():
        eq(arr,replay[k])
    eq(report['ci']['missing'], [0.,0.,0.])
    x = np.r_[np.full(4, .5), np.full(4, .25)]
    results = policy.interval(dict(a=x, b=-x), 4, 100)
    eq(results['a'], np.full(3, .375))
    eq(results['b'], np.full(3, -.375))


def tests():
    test_mechanism()
    test_causality()
    test_decisions()
    test_end_to_end()


if __name__ == '__main__':
    tests()
    print('Strict decisions, causality, work and end-to-end synthetic study passed')
