"""F502. Verify strict and directional decisions, ties, replacements and eligibility."""
import numpy as np
import namecheck_scores as scores
from namecheck_reader import ALL, counts

eq = np.testing.assert_array_equal


def fixtures():
    z = np.zeros((128,2,5),'f4')
    z[:80,0,0] = 1.
    z[:80,1,1] = 1.
    z[:,:,3] = .2
    data = dict(tgt=np.tile([0,1],(128,1)))
    for i,k in enumerate(('Full',*scores.ORDER)):
        a = z.copy()
        a[:i*4,:,0] = 3.
        a[80:80+i*4] = z[:i*4]
        data['Lead'+k] = a
        data['Gap'+k] = np.zeros_like(a)
    return data


def tests():
    s = np.array([[[4.,1.],[1.,4.]],[[3.,1.],[3.,2.]],[[0.,1.],[2.,1.]],[[2.,2.],[1.,3.]]])
    wins,change = scores.events(s)
    eq(wins,[True,False,False,False])
    eq(change,[3.,.5,-1.,1.])
    assert scores.decision([0.,0.,1.]) == 'success'
    assert scores.decision([0.,-.1,1.]) == 'inconclusive'
    assert scores.decision([-.1,-.2,1.]) == 'negative'
    raw = fixtures()
    table = scores.outcomes(raw,'Lead')
    assert table['eligible'] and table['decision'] == 'success'
    assert table['tests']['held']['pairs'][0] == 10
    assert table['tests']['count']['pairs'][0] == 0
    assert table['tests']['count']['decision'] == 'negative'
    for i,name in enumerate(scores.ORDER,1):
        stat = table['table'][name]
        assert stat['wins'] == 80 and stat['first'] == 160+i*4
        assert stat['Full']['kept'] == 80-i*4
        assert stat['Full']['gained'] == stat['Full']['lost'] == i*4
        assert stat['total']['margin'][0] == 8 and stat['total']['decision'] != 'negative'
    assert table['table']['Tree']['identity']['decision'] == 'inconclusive'
    assert table['table']['Time8']['identity']['decision'] == 'success'
    assert table['table']['Local']['identity']['decision'] == 'negative'
    gap = scores.outcomes(raw,'Gap')
    assert gap['decision'] == 'unqualified' and not gap['tests']
    assert scores.draws().shape == (5000,128)
    design = counts()
    assert design['Full']['reads'] == 2048.5 and design['Local']['reads'] == 188.5
    assert design['Tree']['summaries']*8 == design['Time8']['summaries']
    assert set(design) == set(ALL)


if __name__ == '__main__':
    tests()
    print('Identity, causal direction, counts, ties and ineligible controls checked')
