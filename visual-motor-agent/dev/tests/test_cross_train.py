import numpy as np
import pytest
import cross_data as C
import shift_data as S


def test_substitution_and_shift():
    C.check_grids()
    for i in (0,2,8,36):
        np.testing.assert_array_equal(C.episode("A",i), S.episode(i))
    table = np.empty(16,int)
    table[C.CYCLE] = np.roll(C.CYCLE,-1)
    assert not np.any(table == np.arange(16))
    page = C.episode("D",1)
    np.testing.assert_array_equal(table[page[:-7]],page[7:])
    np.testing.assert_array_equal(page[:-112],page[112:])
    a,d=C.exam("A"),C.exam("D")
    np.testing.assert_array_equal(a["history"][:,:,-1],d["history"][:,:,-1])
    np.testing.assert_array_equal(table[d["history"][:,:,-1]],d["future"][:,:,6])
    for age in range(7):
        x = np.concatenate((d["history"][age], d["future"][age]),axis=1)
        np.testing.assert_array_equal(x[:,7:],table[x[:,:-7]])
        assert (x[:,30-age] != x[:,23]).all()
        np.testing.assert_array_equal(x[:,29-age],x[:,23])


@pytest.mark.parametrize("partner",["D","Discs"])
def test_stream_order(partner):
    p = C.schedule(partner,False)
    assert len(p)*500 == C.MIXED[-1]
    assert [x[0] for x in p[:1920]] == ["A",partner]*960
    assert all(x[0]=="A" for x in p[1920:2400])
    assert all(x[0]==partner for x in p[2400:])
    assert [x[1] for x in p if x[0]==partner] == list(range(972))
    assert C.schedule(partner,True)==p[1:384:2]
    assert all(t % 500 == 0 for t in C.MIXED)


def test_bad_recording(tmp_path):
    p = tmp_path/"wrong.npy"
    np.save(p, np.zeros((1,64,64),np.uint8))
    with pytest.raises(ValueError):
        C.discs(p)
