"""F493. Synthetic checks of permissions, cumulative risk, and outcome decisions."""
import numpy as np

import visible_policy as rule

eq = np.testing.assert_array_equal


def examples():
    a = np.full((8,32), 3.)
    b = np.full_like(a, 35.)
    b[2] = .5
    b[5] = 2.
    b[6] = 2.5
    lead = np.array([38.,rule.CUTS['cut'],20.,0.,9.,13.,rule.CUTS['old'],0.])
    score = np.array([1.,3.,4.,1.,.5,3.001,1.,0.])
    return lead, score, a,b


def test_calibration():
    lead = np.zeros(3072)
    lead[:32] = 70.
    score = np.arange(3072,dtype='f8')
    score[:32] = 10000.
    boundary = rule.cutoff(score,lead)
    assert boundary == 3072-47
    w = rule.commit(score,lead,boundary)['Visible']
    assert (w == .75).sum() == 32 and (w == .0625).sum() == 46
    assert rule.cutoff(-score,lead) == 0.
    tied = rule.commit(np.ones(3072),lead,1.)
    eq(tied['Visible'],tied['Selective'])
    eq(tied['Order'],tied['Selective'])
    eq(tied['Rotate'],tied['Selective'])


def test_assignments():
    lead,score,a,b = examples()
    w = rule.commit(score,lead,3.,4)
    eq(w['Visible'],[.75,0.,.0625,0.,0.,.0625,0.,0.])
    eq(w['Order'],[.75,.0625,0.,0.,0.,0.,.0625,0.])
    eq(w['Rotate'],[.75,0.,0.,.0625,0.,0.,0.,.0625])
    assert w['Soft'][6] == .0625 and w['Selective'][1] == 0.
    ties = rule.commit(score,np.zeros_like(lead),3.,4)
    eq(np.flatnonzero(ties['Order']),[0,4])
    right = np.arange(8)<3
    rows, table = rule.assess(w,a,b,right,False,4)
    eq(rows['Visible']['Positions'], [950,949,1076,949,949,1076,949,949])
    assert table['Visible']['true_small'] == 1
    assert table['Visible']['tenth'] == table['Recalibrated']['tenth'] == 1
    assert table['Visible']['worst'] == 2.
    assert 0.093 < table['Recalibrated']['small_worst'] < .094
    for name in rule.MATCHED:
        assert table[name]['positions'] == table['Visible']['positions']
    backup = b.copy()
    backup[:,4:] = 1.1
    revised,_ = rule.assess(w,a,backup,right,True,4)
    for p in rule.ARMS:
        eq(revised[p]['Weight'][:,:5],rows[p]['Weight'][:,:5])
        eq(revised[p]['Cost'][:,:4],rows[p]['Cost'][:,:4])
        eq(revised[p]['Prior'],w[p])


def test_report():
    lead, score, a, b = examples()
    z = np.zeros(8, bool)
    inputs = dict(Present=dict(recent=a,candidate=b,right=~z),
                  Missing=dict(recent=a,candidate=a,right=z))
    locked = dict(Present=rule.commit(score,lead,3.,4),Missing=rule.commit(score,lead,3.,4))
    raw, report = rule.report(inputs,locked,False,4,100)
    reversed_raw, check = rule.report(inputs,locked,True,4,100)
    assert report == check
    for k,v in raw.items():
        eq(v,reversed_raw[k])
    eq(report['ci']['missing'],[0.,0.,0.])
    assert report['decision']['transfer'] == 'negative'
    assert report['ci']['Selective'][0] > 0
    assert report['rows']['Present']['Visible']['gain'] > report['rows']['Present']['Order']['gain']


def test_decisions():
    ci = dict(soft=[.2,.14,.22], high=[.01,.005,.02], harmed=[.025,.019,.03],
              missing=[.001,-.002,.002], guard=[.0001,-.001,.002],
              margin=[.012,.001,.02], Selective=[.02,.01,.03],
              Rotate=[.021,.013,.035], Order=[.022,.007,.036])
    success = rule.judge(ci,2.)
    assert set(success.values()) == {'success'}
    for name in ('Selective','Order','Rotate'):
        assert rule.judge(dict(ci,**{name:[0.,-.1,.1]}),2.)['useful'] == 'negative'
        assert rule.judge(dict(ci,**{name:[.01,0.,.1]}),2.)['useful'] == 'inconclusive'
    assert rule.judge(dict(ci,soft=[.009,.008,.01]),1.)['transfer'] == 'inconclusive'
    assert rule.judge(dict(ci,harmed=[.029,.02,.04]),1.)['transfer'] == 'inconclusive'
    assert rule.judge(dict(ci,harmed=[.031,.027,.04]),1.)['transfer'] == 'negative'
    assert rule.judge(ci,2.1)['transfer'] == 'negative'
    inputs = {name:dict(decision=dict(success)) for name in rule.PRIMARY}
    inputs['P1G96']['decision']['useful'] = 'negative'
    assert rule.aggregate(inputs) == dict(useful='negative',transfer='success')


def tests():
    test_calibration()
    test_assignments()
    test_report()
    test_decisions()


if __name__ == '__main__':
    tests()
    print('Cutoffs, matching, severe losses, causality and report decisions verified')
