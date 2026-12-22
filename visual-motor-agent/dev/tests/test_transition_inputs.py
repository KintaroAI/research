import numpy as np

import transition_inputs as T


def test_fresh_boards_and_runs():
    first = []
    for i in range(T.FILMS):
        data = T.world(i)
        assert data["pages"].shape==(430,16)
        assert len(data["labels"])==3000 and data["labels"][0]==2-(i%2)*2
        assert set(data["labels"])=={0,2}
        first.append(tuple(data["initial"]))
        ends = np.r_[0,np.flatnonzero(np.diff(data["actions"]))+1]
        assert all(8<=n<=16 for n in np.diff(ends))
    assert len(set(first))==32


def test_skip_masks_do_not_change_selected_context():
    blind = np.repeat([2,0],[30,39]).astype(np.uint8)
    labels = np.repeat([2,0],[50,50]).astype(np.uint8)
    x = T.schedules(2,blind,labels)
    assert (x==3).sum(1).tolist()==[0,31,31]
    assert (x[1,19:50]==3).all()
    assert ((x==3)|(x==blind)).all()
    assert (x[1]!=x[2]).any()
