import numpy as np
from drift_inputs import indices, widths
from retime_inputs import exposure


def test_balanced_triplets_and_ends():
    for i in range(16):
        x = widths(i)
        assert x.sum()==7*358 and (x[[0,1,-2,-1]]==7).all()
        assert (np.sort(x[2:-2].reshape(-1,3),axis=1)==[5,7,9]).all()
    assert (widths(0)!=widths(1)).any()


def test_rolling_matches_separate_windows_with_wrap():
    for sizes in ([5,7,9]*5,[44],[7]*8,[1]*60,[9,8,7,5,3,5,5,9,9,7,6,4,1]):
        frames = np.repeat(np.arange(len(sizes),dtype=np.uint8),sizes)[:,None,None]
        pos,mapping = indices(frames)
        idx = (np.arange(len(frames))[:,None]+np.arange(38))%len(frames)
        runs,_ = exposure(frames[idx])
        ok = runs[:,0]>=0
        np.testing.assert_array_equal(ok,mapping>=0)
        np.testing.assert_array_equal(pos[mapping[ok]],np.take_along_axis(idx[ok],runs[ok],axis=1))


def test_unseen_tail_has_no_effect_on_eligibility_or_content():
    frames = np.repeat(np.arange(20),7)[:,None,None]
    def prefix(x):
        pos,idx = indices(x)
        return [None if i<0 else x[pos[i]].ravel().tolist() for i in idx[:101-37]]
    before = prefix(frames)
    frames[101:] = 4
    assert before==prefix(frames)
