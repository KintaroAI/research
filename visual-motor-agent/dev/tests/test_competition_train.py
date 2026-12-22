import numpy as np
import pytest

import absence_train
import competition_inputs as I
import cross_data


def test_first_independent_cycle_with_full_disagreement():
    rng = np.random.default_rng(333)
    for trial in range(3):
        order = rng.permutation(16)
        successor = np.empty(16,int)
        successor[order] = np.roll(order,-1)
        differs = successor != cross_data.substitute(np.arange(16),1)
        assert differs.all() == (trial == 2)
    np.testing.assert_array_equal(I.substitute(np.arange(16),1),successor)
    ids = np.arange(16)
    for shift in range(1,16):
        assert (I.substitute(ids,shift) != ids).all()
    np.testing.assert_array_equal(I.substitute(ids,16),ids)


def test_matching_pages_across_rules_and_ages():
    exam = I.exam()
    observed = exam["history"]
    assert observed.shape == (7,128,24,16)
    for rule in ("A","D"):
        other = cross_data.exam(rule)
        np.testing.assert_array_equal(observed[:,:,-1],other["history"][:,:,-1])
    assert (exam["future"][:,:,6]!=other["future"][:,:,6]).all()
    for age in range(7):
        board = observed[age,:,-1]
        full = np.concatenate([observed[age],exam["future"][age]],axis=1)
        for t in range(-23,9):
            want = I.substitute(board,(age+t)//7)
            np.testing.assert_array_equal(full[:,23+t],want)
        assert (exam["future"][age,:,6,None,:]!=observed[age]).all()


def test_continuation_carries_last_31_frames_and_never_passes_rule_labels(tmp_path,monkeypatch):
    previous = np.lib.format.open_memmap(tmp_path/"frames.npy",mode="w+",dtype="u1",shape=(240031,64,64))
    previous[-31:] = np.arange(31)[:,None,None]
    monkeypatch.setattr(I,"verify",lambda path,sha:path)
    monkeypatch.setattr(I,"BLOCKS",2)
    monkeypatch.setattr(I,"LENGTH",1000)
    monkeypatch.setattr(I.tempo_inputs,"validate",lambda _:None)
    frames,meta = I.continuation(tmp_path)
    np.testing.assert_array_equal(frames[:31],previous[-31:])
    assert set(meta)=={"boards","phase"}
    for j in range(2):
        x = np.random.default_rng([333,j,0]).permutation(16)
        age = np.random.default_rng([333,j,1]).integers(7)
        for t in (0,1,6,7,112,499):
            board = I.substitute(x,(age+t)//7)
            np.testing.assert_array_equal(frames[31+j*500+t],cross_data.render(board))


def test_held_e_orbits_are_rejected_even_without_cross_rule_check(monkeypatch):
    monkeypatch.setattr(I.tempo_inputs,"validate",lambda _:None)
    start = I.exam()["history"][0,:1,-1]
    with pytest.raises(ValueError,match="Overlapping E boards"):
        I.pages(I.substitute(start,3))


def test_only_writer_changes_restart_countdown():
    proposals = np.ones(1000,np.uint8)
    prior = np.full(31,2,np.uint8)
    learn = absence_train.mask("Steady",proposals,prior)
    np.testing.assert_array_equal(np.flatnonzero(learn),np.arange(31,1000))
    assert learn[500]  # A fresh board is invisible to the writer.
    assert I.CHECKPOINTS == tuple(sorted((*I.SAVES,1000)))
    assert I.SAVES[-1] == I.LENGTH == 48000
