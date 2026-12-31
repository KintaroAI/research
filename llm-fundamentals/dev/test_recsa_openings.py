"""F528. CPU fixtures for scoring, positions, controls and matched comparisons."""
import numpy as np
import recsa_openroute as route
from recsa_openstats import counts,strict,fixtures


def test_metrics():
    assert fixtures()==8
    scores = np.array([[2,0,1,3],[0,1,1,2],[2,1,1,1],[5,1,1,4]])
    assert counts(strict(scores))==[2,1,1]


def test_locations():
    cues = np.arange(880,13170,16)
    q = np.full(len(cues),16382)
    a = route.requests(dict(cue=cues,q=q),{},True)
    np.testing.assert_array_equal(a['Oracle'][:,0],cues//8*8)
    np.testing.assert_array_equal(a['Wrong'][:,0],cues//8*8^64)
    for v in a.values():
        assert np.all(v[:,2]>=0)
        np.testing.assert_array_equal(v[:,1],q-128)


if __name__=='__main__':
    test_metrics()
    test_locations()
    print('F528 unit tests passed')
