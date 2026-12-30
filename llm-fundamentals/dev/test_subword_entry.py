"""Controls for placement and competition under fixed work."""
import unittest
import numpy as np
import entry_beam as beam
import entry_probe as probe


def route():
    # A hidden winner lies in the newest tree under three weak but directional splits.
    slots=np.arange(98304,dtype='<i4').reshape(-1,3)
    data=np.zeros((65518,512),dtype='<f2')
    layers=beam.forest.layers(beam.forest.PRIMARY,data)
    for d in range(14):
        layers[d][:,0]=.8
        if d<7:
            layers[d][-2:,0]=(.1,.2 if d>=4 else .99)
    q=np.zeros((1,512))
    q[:,0]=1
    for k in beam.METHODS:
        trace=beam.search(q,slots,data,k)
        assert (98303 in trace['leaves'])==(k=='Three')
        assert trace['visits'].shape==(1,382) and trace['leaves'].shape==(1,48)
    layers[3][-1,0]=.2
    assert 98303 not in beam.search(q,slots,data,'Three')['leaves']
    layers[3][-1,0]=.99
    layers[6][-2:,0]=(.7,.1)
    assert 98303 not in beam.search(q,slots,data,'Three')['leaves']


def seats():
    group=np.array([[0]*16+[5,5,6,6,7,7,8,8]])
    values=np.array([[.85]*16+[.1,.7,.1,.3,.1,.2,.1,.2]])
    for k,want in [('Plain',[]),('One',[21,23]),('Three',[17,19,21,23]),
                   ('First',[16,18,20,22]),('Gap',[17])]:
        selected,n=beam.choose(values,group,6,k)
        assert len(np.unique(selected))==16
        assert set(selected.ravel())==set(want+list(range(16-len(want))))
        if k!='Gap':
            assert n==len(want)
    for k in beam.METHODS:
        out,_=beam.choose(values,group,3,k)
        np.testing.assert_array_equal(out[0],np.arange(16))


def thresholds():
    ids=np.tile(np.arange(12),(2,1))
    scores=np.ones((2,12))
    row=probe.hits(ids,scores,np.tile([1.,.5],(2,1)),0)
    np.testing.assert_allclose(row[:,0],6.)
    assert not row[:,1:].any()
    x=np.arange(768)
    r=probe.ratio(x*2,x*3)
    np.testing.assert_allclose([r['estimate'],*r['ci95']],2/3)
    def case(late=.05,all_change=-.01,low=-.01,first=.02):
        d=dict(Plain=dict(late=dict(estimate=late,ci95=[.01,.1]),
                          total=dict(estimate=all_change,ci95=[low,.02])),
               First=dict(late=dict(estimate=first,ci95=[.001,.05])))
        return probe.decision(d)
    assert case()=='success' and case(late=.049)=='negative'
    assert case(low=-.015)=='inconclusive' and case(first=0.)=='negative'
    assert case(all_change=-.011)=='negative'


class Entry(unittest.TestCase):
    def test_placement(self):
        probe.placements()

    def test_late_route(self):
        route()

    def test_counts(self):
        seats()

    def test_threshold(self):
        thresholds()


if __name__=='__main__':
    unittest.main()
