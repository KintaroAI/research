import numpy as np
import pytest

import seventh_media as M


def test_base_index_moves_only_in_compact_forecast_tables():
    assert M.route_indices(np.array([3,5,0]),4).tolist()==[3,4,0]
    assert M.route_indices(np.array([4,5,0]),5).tolist()==[4,5,0]
    with pytest.raises(ValueError):
        M.route_indices(np.array([4]),4)


def test_incomplete_new_writer_run_does_not_confirm():
    assert M.first_confirmed(np.r_[np.full(63,4),5,np.full(63,4)]) is None
    assert M.first_confirmed(np.r_[np.full(63,4),5,np.full(64,4)])==128


def test_held_boards_are_matched_and_conflicts_disjoint():
    ex = dict(D=M.cross_data.exam("D"),F=M.nearby_inputs.exam(),G=M.G.exam())
    d = M.matched(ex)
    for age in M.AGES:
        old,new = d.cells[age]
        assert len(set(old)|set(new))==6
        np.testing.assert_array_equal(d.pages["D",age][1],d.pages["G",age][1])
        for w in M.RULES:
            target = d.pages[w,age][-1]
            guess,_ = M.decode(target[None,None],np.arange(16)[None,None])
            np.testing.assert_array_equal(guess[0,0],d.answers[w,age])
    with pytest.raises(ValueError):
        M.matched(dict(ex,G=ex["F"]))


def test_memory_counts_use_one_fewer_adam_history_and_one_extra_key():
    assert M.capacity(4)==620544
    assert M.capacity(5)==573696
    assert M.capacity(4)-M.capacity(5)==4*(15808-4096)
    with pytest.raises(ValueError):
        M.capacity(6)
