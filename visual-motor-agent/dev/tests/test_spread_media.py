"""Task 00305. Check chronology and the assignment annotations."""
import numpy as np
import pytest

import spread_media as M


def test_same_a_episode_across_orders():
    for order in M.ORDERS:
        np.testing.assert_array_equal(np.sort(M.source_indices(order)),np.arange(1632))
    first,swapped = (M.source_indices(o) for o in M.ORDERS[:2])
    assert first[699]==swapped[219]==699
    assert first[192]==swapped[672]==192
    assert first[1152]==swapped[1152]==1152


def test_recording_and_offset():
    class Tape:
        def __getitem__(self,index):
            return np.arange(index.start,index.stop)
    frames,_ = M.history(Tape(),192,4)
    np.testing.assert_array_equal(frames,960*500+4+np.arange(24))
    frames,_ = M.history(None,1152,6)
    np.testing.assert_array_equal(frames,M.cross_data.render(M.cross_data.episode("D",192)[6:30]))


def test_displayed_cutoff_uses_only_prior_episodes():
    keys = np.array([[1.,0.]]*8+[[.6,.8]])
    action = M.decision("Spread",keys,np.zeros(8,int),1)
    assert action.new and action.cutoff==.8 and action.scores[0]==.6
    assert action.counts.tolist()==[8,0,0]
    warm = M.decision("Spread",keys[1:],np.zeros(7,int),0)
    assert not warm.new and warm.cutoff==.5
    with pytest.raises(ValueError,match="disagree"):
        M.decision("Spread",keys,np.zeros(8,int),0)


def test_empty_and_full_slots_hide_the_cutoff():
    keys = np.eye(4)
    first = M.decision("High",keys[:1],np.array([],int),0)
    full = M.decision("High",keys,np.arange(3),0)
    assert first.new and first.cutoff is None
    assert not full.new and full.cutoff is None
