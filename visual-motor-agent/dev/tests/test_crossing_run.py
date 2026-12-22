"""Task 00297. No forecast sees the outcome or the next schedule decision."""
import numpy as np
import pytest

from crossing_cache import catalogue,history
import crossing_run as R
import cross_data as data


def test_orbit_and_window_across_a_real_change():
    boards,past = catalogue()
    assert boards.shape==(8192,16) and past.shape==(8192,3)
    original = data.exam("A")["history"][3,:4]
    assert np.array_equal(original,history(boards[::2048],past[::2048]))
    trace = np.array([1,1,1,0,0,1,0,1],np.uint8)
    idx = R.address(0,trace)
    for q in idx:
        visible = history(boards[q],past[q])
        np.testing.assert_array_equal(visible[:-1,7:],visible[1:,:-7])
        for i,t in enumerate(trace):
            b = boards[q[i]]
            expected = data.substitute(b,1) if t else np.roll(b,1)
            np.testing.assert_array_equal(boards[q[i+1]],expected)
    np.testing.assert_array_equal(R.address(0,trace[:4]),idx[:,:5])


def test_causal_and_provisional_return():
    errors = [(2.,0.),(2.,0.),(0.,2.),(2.,0.),(2.,0.),(2.,0.),(2.,0.)]
    cue = [0,1,1,0,1,1,1,1]
    p = R.choose(cue,errors)
    for t in range(1,len(cue)):
        np.testing.assert_array_equal(R.choose(cue[:t],errors[:t-1]),p[:,:t])
    assert p[5].tolist()==[0,0,1,0,0,1,1,1]
    assert p[4,3]==1 and p[5,3]==0
    np.testing.assert_array_equal(p[3],p[6])
    with pytest.raises(ValueError):
        R.choose(cue,errors+[(1.,2.)])


def test_paired_schedules():
    for i in range(128):
        a,x = R.calendar(i,"stable")
        d,y = R.calendar(i,"rapid")
        assert a[0]==d[0]==i%2
        for mode,n in zip(("clean","short","long"),(0,40,72)):
            mask = x[mode]
            np.testing.assert_array_equal(mask,y[mode])
            assert mask.sum()==n
            if n:
                edges = np.flatnonzero(np.diff(mask.astype(int),prepend=0,append=0))
                assert len(edges)==32 and np.diff(edges)[1::2].min()>=8
                assert edges[0]>=8 and edges[-1]<=504
        assert (x["short"]<=x["long"]).all()
        for row,low,high in ((a,48,80),(d,8,16)):
            lengths = np.diff(np.r_[0,np.flatnonzero(np.diff(row))+1])
            assert low<=lengths.min()<=lengths.max()<=high
